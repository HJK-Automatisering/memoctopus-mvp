import { TranscriptSegment } from '@/types';
import { getLlmClient, llmModel } from './llm-client';
import { countTokens, getLlmLimits, promptRoomTokens } from './llm-limits';

// Output cap for the chapter JSON: at most 14 chapters, each a title plus a
// one-or-two sentence summary. Without it the model is handed whatever remains
// of the context window, and a long transcript leaves too little to finish the
// JSON — which surfaces as a parse failure in the catch below, not as an error.
const CHAPTERS_MAX_OUTPUT_TOKENS = 2_000;

export interface TranscriptChapter {
  id: string;
  title: string;
  summary: string;
  startTime: number;
  endTime: number;
  segmentIndices: number[];
}

export async function groupIntoChapters(segments: TranscriptSegment[]): Promise<TranscriptChapter[]> {
  if (segments.length === 0) return [];

  const totalDuration = segments[segments.length - 1]?.end ?? 0;
  const mins = totalDuration / 60;
  const range =
    mins < 5  ? '1' :
    mins < 15 ? '1–2' :
    mins < 30 ? '2–4' :
    mins < 60 ? '3–6' :
    mins < 90 ? '5–9' :
                '7–14';

  const prompt = await fitChaptersPrompt(segments, mins, range);

  const response = await getLlmClient().chat.completions.create({
    model: llmModel('gpt-4o'),
    max_tokens: CHAPTERS_MAX_OUTPUT_TOKENS,
    messages: [{ role: 'user', content: prompt }],
  });

  const raw = response.choices[0]?.message?.content ?? '';
  try {
    const jsonMatch = raw.match(/\{[\s\S]*\}/);
    if (!jsonMatch) throw new Error('No JSON object found in response');
    const parsed = JSON.parse(jsonMatch[0]) as {
      chapters: Array<{ startIndex: number; title: string; summary: string }>;
    };

    if (!Array.isArray(parsed.chapters) || parsed.chapters.length === 0) throw new Error('Empty chapters');

    // Sort by startIndex and clamp to valid range
    const sorted = [...parsed.chapters]
      .sort((a, b) => a.startIndex - b.startIndex)
      .map((ch) => ({ ...ch, startIndex: Math.max(0, Math.min(ch.startIndex, segments.length - 1)) }));

    // Force first chapter to start at 0
    sorted[0].startIndex = 0;

    // Build contiguous ranges from boundary indices
    const chapters: TranscriptChapter[] = sorted.map((ch, i) => {
      const startIdx = ch.startIndex;
      const endIdx = (sorted[i + 1]?.startIndex ?? segments.length) - 1;
      const segmentIndices = Array.from({ length: endIdx - startIdx + 1 }, (_, j) => startIdx + j);
      return {
        id: `ch-${i}`,
        title: ch.title,
        summary: ch.summary,
        startTime: segments[startIdx]?.start ?? 0,
        endTime: segments[endIdx]?.end ?? 0,
        segmentIndices,
      };
    });

    // Clamp each chapter's endTime to the next chapter's startTime to prevent overlap
    for (let i = 0; i < chapters.length - 1; i++) {
      chapters[i].endTime = Math.min(chapters[i].endTime, chapters[i + 1].startTime);
    }

    return chapters;
  } catch (err) {
    console.error('[chapters] parse failed, using fallback:', err);
    return [
      {
        id: 'ch-0',
        title: 'Transskription',
        summary: 'Hele mødetransskriptionen.',
        startTime: segments[0]?.start ?? 0,
        endTime: segments[segments.length - 1]?.end ?? 0,
        segmentIndices: segments.map((_, i) => i),
      },
    ];
  }
}

// ─── Fitting the prompt into the context window ──────────────────────────────

// Shorten segments at most this many times before giving up.
const MAX_SHRINKS = 6;

// Below this many characters per segment there is too little left to tell topics apart.
const MIN_SEGMENT_CHARS = 40;

// Margin under the exact ratio when shrinking, so one pass usually lands inside the room.
const SHRINK_SAFETY = 0.9;

function renderSegments(segments: TranscriptSegment[], maxChars: number): string {
  return segments
    .map((s, i) => {
      const text = s.text.length > maxChars ? `${s.text.slice(0, maxChars).trimEnd()}…` : s.text;
      return `[${i}] ${fmt(s.start)} [${s.speaker}]: ${text}`;
    })
    .join('\n');
}

function buildChaptersPrompt(
  transcriptText: string,
  mins: number,
  range: string,
  lastIndex: number,
  shortened: boolean,
): string {
  return `Analyser denne mødetransskription og identificer emneskift.

Hvert segment er markeret med sit indeks [0], [1] osv. og tidsstempel.${
    shortened ? '\nLange segmenter er afkortet (markeret med …) — brug det, der er med, til at finde emneskiftene.' : ''
  }
Mødelængde: ca. ${Math.round(mins)} minutter → brug ${range} kapitel${range === '1' ? '' : 'er'}.

Transskription:
${transcriptText}

Returner JSON uden markdown:
{
  "chapters": [
    {
      "startIndex": 0,
      "title": "Kapiteloverskrift på dansk (maks 8 ord)",
      "summary": "Kort resumé af hvad der diskuteres (1-2 sætninger på dansk)"
    }
  ]
}

Regler:
- Første kapitel starter ALTID ved startIndex 0
- startIndex skal være stigende for hvert kapitel
- Det sidste kapitel dækker automatisk resten af transskriptionen til og med segment ${lastIndex}
- Antal kapitler: ${range}
- Titler og resuméer på dansk
- Opdel efter emne, ikke kronologi`;
}

// The whole transcript goes in one call, so a long meeting used to overflow the window
// (a 1.5 h meeting on a 16k Gemma: 14385 input + 2000 output tokens) and every chapter
// request failed with a 400. Every segment stays in — the model must see each index to
// place a boundary — but when the prompt does not fit, each segment's text is cut to a
// shared maximum length, shrunk until the prompt fits. Topic shifts survive that well;
// the full text is still what the referat is written from.
async function fitChaptersPrompt(
  segments: TranscriptSegment[],
  mins: number,
  range: string,
): Promise<string> {
  const lastIndex = segments.length - 1;
  const room = promptRoomTokens(0, {
    contextTokens: getLlmLimits().contextTokens,
    maxOutputTokens: CHAPTERS_MAX_OUTPUT_TOKENS,
  });

  const build = (maxChars: number, shortened: boolean) =>
    buildChaptersPrompt(renderSegments(segments, maxChars), mins, range, lastIndex, shortened);

  let maxChars = segments.reduce((max, s) => Math.max(max, s.text.length), 0);
  let prompt = build(maxChars, false);
  let tokens = await countTokens(prompt);
  for (let shrinks = 0; tokens > room; shrinks++) {
    if (shrinks >= MAX_SHRINKS || maxChars <= MIN_SEGMENT_CHARS) {
      throw new Error(
        `[chapters] prompt is ${tokens} tokens against room ${room} after ${shrinks} shrinks ` +
          `(${segments.length} segments, ${maxChars} chars each at most)`,
      );
    }
    // Aim for the character length the room allows at this prompt's chars/token, and
    // search the largest per-segment cap that renders within it: one cap applies to all
    // segments, so cutting it by the overflow ratio alone barely moves a transcript whose
    // long segments are few. The token count below is the real check.
    const targetChars = Math.floor(prompt.length * (room / tokens) * SHRINK_SAFETY);
    let lo = MIN_SEGMENT_CHARS;
    let hi = maxChars - 1;
    while (lo < hi) {
      const mid = Math.ceil((lo + hi) / 2);
      if (build(mid, true).length <= targetChars) lo = mid;
      else hi = mid - 1;
    }
    maxChars = lo;
    prompt = build(maxChars, true);
    tokens = await countTokens(prompt);
  }
  return prompt;
}

function fmt(seconds: number): string {
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = Math.floor(seconds % 60);
  if (h > 0) return `${h}:${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
  return `${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
}
