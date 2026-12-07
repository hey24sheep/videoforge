---
name: script-doctor
description: Write or fix a videoforge episode script until it passes the script bar (blind viewer-transcript critics >= 7, story matches earlier episodes). Use before ANY episode production, and whenever the user says the dialogue/story is bad, broken, not enticing, or makes no sense.
---

# script-doctor

Script bar: a script ships to production only when the judges score it >= 7 mean with no criterion < 5,
the story matches the earlier episodes, and the user approves it. Never start GPU work on an unapproved script.

## 0. Series first (a series may run 10-15 episodes)
- Read `series/<s>/season_arc.md` before writing. Each episode spends a small reveal budget; never resolve the saga question.
- Use the installed creative-writing skills: `story-planning` (arc-design, structural-problems), `story-workflow`
  (2 critique rounds per piece, then present to the user), `reader-sim`, `story-review/resources/developmental-edit.md`.
- Critic prompt adds: "It is episode N of a M-episode serial. Viewers have seen: <2-line recap>." (real viewers have).

## 1. Load canon first (never write before this)
- `series/<s>/bible.md`, every earlier episode's `episode.yaml` dialogue (`grep -n "text:"`) and its on-screen text layers.
- Write a FACT SHEET (in the episode's HANDOFF.md): who called whom, when, what was found, what each character can
  physically know, when each clue appeared, what the earlier episodes said word for word. Every line must obey it.
  Patching lines without a fact sheet stalled at 5.5-6.6 for six rounds on a test episode.

## 2. Craft rules (any genre; the series' `genre:` and bible set the tone)
- Short-episode shape: hook in the first 3 s (a face, a conflict, or an impossible image + one stakes line),
  one escalation, a turn, an ending that leaves a question one beat before resolution. Ask: what is different at the end?
- A confrontation is a power shift: one side starts in control, the other pushes back with a plausible reason, turns
  it around (subtext: the thing they can't say), and gives way only to something they can't dodge (an object, a
  sightline, a choice), never to one soft line. Make clear what each side stands to lose.
- Setups and payoffs: plant early, pay off later; everything the payoff needs is visible on screen and physically
  plausible (an object lasts as long as the story needs it; a searched place can't still hide it; nobody knows what
  they never saw).
- Characters only say what they could know. Keep at most ONE unexplained element per episode, framed as intended.
- Narrated series: the narrator's voice-over stays, short punchy lines.
- Lines carry conflict or subtext; cut lines that only explain.

## 3. Viewer transcript
Write `<ep>/viewer_Pn.md`: one line per shot = [what is on screen] + who speaks + the line. No logline, no notes:
critics get ONLY what a viewer sees and hears (critics who read the logline rated a confusing script clear).

## 3b. Choosing between drafts (use this for drama decisions; section 4 is the logic check)
The section-4 loop alone (critics list every gap, patch, re-score) tends to plateau and produces "a radio play of
facts": scenes that explain instead of play. Read the series' CRAFT.md first, if it has one. Write 2-3
structurally different spines as timed beat sheets (sound, silence); rank them pairwise against the approved
previous episode with persona judges (genre showrunner, development exec, vertical phone viewer); drama 70 %, logic
capped at the 3 worst "lost" points; max 2 patch rounds; the user picks (`vf script-judge prompts` + `table`).

## 4. Judges
- Opus x2 and Sonnet x2, each a fresh agent, neutral prompt (template below), runs in parallel, run in background.
- Plus your own judgement: read the transcript cold as a viewer and list gaps before the critics do.
- Means computed by you (8 criteria). Sonnet varies +-0.5 run to run: average runs, never trust one.
- Fix the gaps that 2+ judges name; re-score. Record every round's scores in the episode HANDOFF.md.

Critic prompt (do not add hints, do not say which draft is new):
"You are a first-time viewer test for a <length> vertical <genre> short. Read the shot-by-shot transcript at <path>.
Each line is what is on screen [in brackets] and what is heard. You know nothing else about the series. Treat it as
watched once at normal speed. A. Retell the story in at most 5 plain sentences. B. List every moment where a viewer
would be confused, lost, bored, or notice a logic gap (shot number + why). C. Integer 1-10 with one sentence of
evidence each: hook, clarity, suspense, dialogue, confrontation (if any), believability, ending, visual proof.
Do not rewrite it. End with the one change that would most improve it. Plain text, under 450 words."

## 5. Hand to the user
Send the full script as readable lines + the score table + what changed. Wait for approval.
