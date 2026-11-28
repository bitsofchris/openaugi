# Changelog

## Unreleased

**augi-ui: the line above the prompt is off by default.** The band now shows only
with `band: yes` (⚙️ Setup, *a line above the prompt*); unset or `no` hides it.

**augi-ui: the pane closes from its own side.** In the desktop app the close mark on
the pane's frame could leave the pane open, while the engine closes it on that same
request (checked over the stream-json protocol the app speaks: `ui_close` answers
`closed: true`). The pane now has `✕ close` at its foot and `/augi close`, both calling
`$.ui.close`, so closing no longer depends on the app's mark. `/augi` no longer says
"Augi is open" when the pane was not placed; it names the reason.

**A `#` in a file name no longer breaks links to it.** The heading fix split every target
at `#`, so a path-form link to an imported file named like `#828 Episode` resolved to
nothing (the new dropped-edge WARNING caught it on the first live ingest). The whole
target is now tried first, and every file is also indexed by its vault path, so
`[[folder/note#heading]]` resolves too.

**`openaugi backfill-orphans` cleans up what deleted and moved notes left behind.**
Orphan data blocks with no live source, documents whose file is gone, moved augi-keyed
documents still under their old path, and embedding rows of deleted blocks. Nothing a
fresh parse of the vault produces is deleted. `check-graph` also compares each unchanged
note's stored entries with a fresh parse (`entries_missing` / `entries_extra`).

**Deleting a note deletes its blocks.** Removing a note's document cascaded its edges but
left the data blocks it contained: contained by nothing, still embedded, still found by
search. Ingest now deletes a removed note's document together with its entries, their
embeddings (`vec_blocks` rows, which no foreign key reaches, were also left behind by
every edited block) and their search rows. A note with an `augi_id` that is moved or
renamed keeps its document and edges and records the new path; its entries are
re-created under it (routing on the entries themselves is not carried over). A deleted
note with an `augi_id` is now found and removed.

**`[[note#heading]]` and `[[note#^block]]` link to the note.** The part after `#` was
taken as part of the file name, so every heading or block link resolved to nothing and
no edge was stored. Notes ingested before this keep their missing edges until edited;
`openaugi backfill-document-links --all-links` restores them.

**`openaugi check-graph`: does the stored graph still say what the vault says?** A
read-only checker for silent drift: duplicate documents, edges with a missing endpoint,
data blocks no document contains (or the wrong one), documents whose file is gone or
whose id breaks the identity rule, and wikilinks in unchanged notes whose stored edges
differ from a fresh parse. Exits 1 on drift. Ingest now logs a WARNING when it drops an
edge for any reason other than a link to a note that does not exist. Tests: every
ingest test ends with the integrity check, wikilink forms are compared against an
independent oracle, and a table of lifecycle steps must leave an incremental ingest equal
to a fresh one; known-open drift is listed as strict xfails. See
`docs/reference/graph-integrity.md`.

**Wikilinks into a note with an `augi_id` reach it.** A note with `augi_id` in its
frontmatter is keyed on it, but wikilinks were still resolved by path, so a backlink
into such a note pointed at an id it no longer had: dropped at ingest when nothing had
that id, or attached to a stale path-keyed document left from before the note got its
id (which also made title lookups and routing see two documents for one note). Links
now resolve to the target's real document id. When a note gains an `augi_id`, ingest
folds its old document into the new one, moving backlinks from notes that did not
change, routes and recaps. Document-level clustering looks the id up instead of
hashing the path. `openaugi backfill-document-links` (`--dry-run` first) repairs a
database written before this: it folds the stale documents and restores the dropped
backlinks.

**Task launch: back to the `has-session` check, and tests now run on every push.**
The 11/20 change that marked failed launches is reverted: its new session check
asked tmux `display-message`, which exits 0 with empty output for a missing session
whenever any tmux server is running, so every scheduled task after 11/20 09:07 was
skipped as "still running". New `tests/test_task_watcher_real_tmux.py` runs real tmux
on a private socket and fails against that change. The pre-push hook now runs the
test suite.

**augi-ui: capture a task and start a chat on it.** Under `outcome and next`, a field
adds a task to the end of the anchor note's `# Next` (making the heading, before the
Journal, when there is none), and `▶` beside a task drafts a request for this chat to
start a new one on it: briefed to read the section's note first, and filed under the
section. You press enter; the app does not let a mod start a chat itself.

**augi-ui: a Sessions card, and what waits on you above the prompt.** Under the anchor,
`🗂 Sessions · <section>` lists the other chats filed under this chat's section: the
ones whose last turn ended on a question to you first (`⏳`, with that question), then
the ones working (`⚙`), then the rest, each with how long ago. Pressing one opens it.
Each chat's pane records how its own turns end, since the app reports only running or
not; the line above the prompt adds `● N chats wait on you`. The card refreshes every
30 seconds while the pane is open.

**augi-ui: a sidebar section is the anchor.** In the desktop app the pane reads the
sidebar: each section you file chats under stands for one note, the note whose
frontmatter says `section: <name>`, and a chat filed under a section with a note is
anchored on it by itself. The anchor menu lists the sections; one with no note yet
offers `＋ make its note` (a task note and card, as ＋ new task makes) or a card on the
board to link. When the chat is filed in no section and its anchor's note names one, `📂 file this chat under
…` drafts the move for the chat to make (a mod can read the sidebar but not move a
chat). Below the sections the menu still lists the board's cards, so a chat in no section anchors on a note as before; where the sidebar can't be read, as in a terminal, the menu is the board alone.

**augi-ui: Recall leaves the pane.** The Recall card (quiz me, blind grading, the
due ladder, explain it back), its count in the line above the prompt and its two
settings are gone; learning from a chat lives in a skill instead. A `## Recall`
table already in a note is kept as written.

**augi-ui: an update no longer empties an open pane.** When an update changed the
shape of what the pane keeps, a chat the pane had already opened in came back with
no board cards to pick and no anchor, until `/augi`. The pane now loads again on
restart in that case, and loads each part on its own, so one failing read (a note
gone, a server down) no longer leaves the board list empty.

**Frontmatter links are always a list.** Obsidian links a property only when its whole value
is one link, so a value like `sources: "[[A]] · [[B]]"` showed up as a bogus note name in every
`[[` suggestion (and `related: [[A]], [[B]]` was not valid YAML). `write_document` now writes link
values in `extra_frontmatter` as a list, one link per item, splitting a multi-link string for you,
and quotes a `description` or value YAML would misread. `augi-agent.md` carries the same rule for
notes agents write directly, and `scripts/fix_frontmatter_links.py` finds (`--write` fixes) any
already in the vault.

**Session cards and the chat harvest stop mistaking harness text for the human.** A user turn
can be several text blocks: an image placeholder (`[Image: original …]`), a `<system-reminder>`,
then what was typed. The filter judged the whole turn by its first block, so cards were titled
after the image placeholder or `[Request interrupted by user]`, and turns with a reminder in
front were dropped. `session_cards.py` and `session_harvest.py` now drop harness blocks and
placeholder lines one at a time and keep the human's words.

**augi-ui 0.19.0: a line above the prompt.** One row where you already look: this
chat's anchor, what waits on you (or its next step) from the State card, and
recalls due. Pressing it opens the pane. `band: no` under Setup hides it.

**augi-ui 0.19.0: close out an anchor.** `✓ close out` in the Anchor card asks once,
then ticks the anchor's card on the board, ticks its line in this week's note,
and marks this chat done in the note's Chats list, so the board and the week stop
going stale as chats finish.

**augi-ui 0.19.0: one button syncs the week, and it only suggests.** With a
week's note, the You card has `⇅ sync this week (N)`. A press writes nothing: it
drafts one table for the chat with every edit the week needs. The sure ones are
worked out by the pane (a plain workstream whose words are an existing note's
name, linked; missing cards; ticks for done ones), the rest the chat resolves
(which note a plain priority is, checkboxes you wrote in a day's entry, cards
that are not this week's, Jira keys). Nothing changes until you answer `all`,
row numbers or `none`. Nothing has to be linked or moved by hand first. The
anchor menu lists this week's workstreams first.

**augi-ui 0.19.0: a week's note in place of today's.** Set `weekNote` (a path with a
date in it, such as `Inbox/{{date:YYYY-MM-DD}} - week.md`) and the You card
keeps this week's note instead of today's. It may be named for any day of the
week; `＋ make this week's note` makes Monday's, with last week's open
workstreams carried over. The checkboxes under `This week` (`weekHeading`) are
the week's workstreams, listed in the card, a linked one opening its note.
`+ log` writes under today's dated entry in it, `### 2026-11-18` (`dayHeading`),
the same one you write that day, words after the date allowed. Done or dropped,
a workstream is just ticked. Drafts and the
chat's brief name the week's note. With `weekNote` empty nothing changes.

**augi-ui 0.19.0: a smaller This chat.** The cards read in the order you use them:
the anchor (its pins now inside it, under the note button), the scratchpad, the
chat's state, then Recall, which starts folded. Two buttons are gone. `＋ sub-task
of <anchor>` made a child note for each small piece of work, which scattered a
few lines over many notes and left board cards to go stale; a piece of an
anchor's work is now a fork of the chat, which keeps the anchor. `💬 draft a
prompt with this context` was never sent once in the usage log, and a chat told
its anchor needs it rarely: it is now `💬 no prompt: just this context`, the
first row of Saved prompts (still `n`).

**augi-ui 0.18.1: a new chat starts with no anchor.** A new chat used to start
on the anchor last picked in its working folder. In the vault that meant every
zzz task run (each a new chat there) was filed into the last note picked, and
grew that note's Agent Log with chats that were never about it. Now only a fork
carries an anchor over, its parent's; any other chat has none, and writes no
Agent Log, until you pick one or paste a pane draft. Picking an anchor no
longer sets a default for the folder.

**augi-ui 0.18.0: a Recall card, to learn from the chat while it works.**
`🎯 Recall` in the pane holds one question about what this chat's agent just
did: why a change was made, what was ruled out, how a piece works. `🎯 quiz me`
asks the chat's own model for it as a side question (a fork: no tools, nothing
added to the chat), so it works mid-turn, and you answer it in your own words
while the next turn runs. A fresh model grades the answer blind: it sees the
question, the claims a full answer makes and your words, never the chat, so it
cannot grade kindly. Then the card shows the grade, one line of feedback, the
mix-up if there was one, the full answer's claims and a follow-up question.
`peek` shows the claims and counts as a miss.

Grades are kept in the anchor's own note, not in a new one: a `## Recall`
table at the end of its `# Agent Log` section, one row per question, so there
is one place to review. A question comes back on a 1, 3, 7, 21 day ladder. The
pane finds what is due across every note with a Recall table; the You card
shows `🎯 N recalls due` and puts the oldest in the card, and `▤ <anchor> ·
Recall` opens the table. `🎓 explain it back` runs a new shipped lens,
`explain-back`: a short HTML explainer of the chat's own work, traced through
the code and the diff, then five say-it-back questions kept in the same table.
`☐ ask after each turn` (`recallAuto`, off by default) asks by itself when a
turn ends, at most every two minutes and never over an answer you have started
typing. Each question is one model call and each grade one more. Both prompts,
`recall-question` and `explain-back`, ship as engine lenses.

0.17.0, out for a few hours, kept grades in a learning-record file per anchor
under `OpenAugi/Learning/` and had a `learnFolder` setting; both are gone.

**augi-ui: the pane offers a chat its task.** A chat with no anchor has
`💡 suggest a task for this chat` in the Anchor card. A Jira key in the git
branch that a board note carries settles it at once; otherwise the chat's own
model picks from the notes on the board, or titles a new task when none fits.
The pane shows the offer with the reason and waits: `link this chat to it`,
`make the task`, or `not a task`. Nothing is linked, made or written before a
press. With `auto after a turn` ticked the offer comes by itself, once per
chat.

**augi-ui: a State card, and the Agent Log is no longer a log.** `📍 State` in
the pane says where this chat stands in four lines (doing, what the last few
turns did, next step, waiting on you). `↻ update` puts that question to the
chat's own model over the conversation as it is, without adding anything to
the chat. The state is per chat: it shows in the card and, with an anchor, is
kept under that chat's own entry in the note's folded chat list, replaced each
time, so two chats on one task never write over each other and nothing grows.
`☐ auto after a turn` (off by default) asks by itself at the end of a turn,
at most every ten minutes; each ask is one more model call. The question is a
saved prompt, `chat-state`: pick another from the card or press `edit prompt`.

The Agent Log section is now only what the pane keeps: the pins, and the
folded chat list with each chat's state. A chat's model is told it is not a
log to fill, and adds a line there only when asked to save something.

**augi-ui: a fork keeps its anchor, and less in the pane.** A forked
chat used to come up with no anchor (it is not a new session, so the folder's
last anchor was not offered), and each fork had to be anchored by hand. A fork
now starts on the anchor of the chat it was forked from: the pane reads the
brief it sent the parent's model out of the conversation the fork opens with.
It needs `tell each chat its anchor` on, which is the default.

Out of the pane: the `📄 Files this chat touched` card (a file is pinned by
pasting its path, or by asking the chat), and the scratchpad's `→ ask` and
`→ today`; an entry now has `→ save to notes` and `✕ drop`, small, under its
text. An artifact the chat publishes is no longer pinned by itself; paste its
link to pin it. The draft button moved from under the pins into the Anchor
card, beside the note buttons. And a pinned `.html` file opens in the browser
instead of the file editor.

**Two lenses that keep the board honest: `board-sync` and `jira-pull`.** Both
are on-demand, answer in chat, and write nothing until the user picks rows by
number. `board-sync` reads every open card, its note, its Agent Log and the
state of any pull request linked there (`gh pr view` when it is installed),
and proposes only what the evidence supports: a sub-item to tick, a clause
that has gone stale, a pull-request link to pin in the Agent Log, a move on a
board whose columns are stages. It never adds, deletes or reorders a card.
`jira-pull` lists the user's open Jira issues with whatever Jira tools the
chat has, matches them to the notes that already carry a `Jira:` key or are
plainly the same work, and for the rest proposes a task note from the task
template and where its card would go. It reads Jira and never writes to it.
In the pane both show under Saved prompts.

**augi-ui 0.16.0: one place to pin, and a pin is a plain bullet.** The
Context card under Always is gone, with what only it held: the pins kept for
every chat, the note search, and the list of recent coding sessions to pin.
What is left is the `📌 Pinned to <anchor>` card in This chat: the pins, a
field to paste one into, `✕ unpin`, and the one draft button under them
(`💬 draft a prompt with this context`, still `n`). A pin row has no tick box
any more, because a pin has one state: it goes into the anchor's drafts. A pin
kept for every chat by an older pane stays in the plugin's store but goes into
no draft.

On the Agent Log a pin is now written `- [[note]] · why it matters` (or
`- file: \`path\` · label`), a plain bullet instead of a ticked box, so a line
a chat adds under `## Context` in that shape is a pin too. **Unpinning ticks the
line off** (`- [x] …`) and keeps it on the log as a record; pinning the same
thing again turns it back into a bullet. A log written before this ticked what
it pinned: there every `- [x]` and `- [ ]` pin line reads as a pin (a
"link only" pin is now simply a pin), and the pane rewrites them as bullets,
with a new intro line, the next time it writes that log. Until then unpinning
on such a log removes the line. Files pinned from the Files card and notes the
chat writes are pinned like any other, not as links.

Also: a row under `📄 Files this chat touched` names the file first and its
folder after it (`register.tsx · augi-ui/hooks`), so a narrow pane cuts the
folder and not the name. And the `today's note goes into every draft` box
moved from the You card to Setup → *What goes into every draft*, beside the
other three.

**augi-ui 0.15.1: the Lenses card is called Saved prompts.** In the pane only:
the card's title, `+ new prompt`, `open the prompts folder`, the Setup labels
and the `/augi usage` report. The files are still lenses in the lens folder,
and the settings keep their names (`lensFolder`, `lensPicks`).

**augi-ui 0.15.0: a smaller pane.** Three things added in 0.13.0 turned out
not to earn their room and are gone. The **Chats on `<anchor>`** card (the
list of chats, `done`, `reopen`, `→ task`, and the agent's questions and saved
notes under it): chats are still filed in the anchor's Agent Log, which is
where to read them. `＋ child chat` and both `copy … for a new chat` buttons:
a new chat in the folder already starts on the anchor and knows its task
note, so there is one way to draft, `💬 draft a prompt with this context`.
And in both pin lists the name now opens the pin (a session copies its resume
command) while the box in front of it is the tick; the `open` button is gone
and `✕ unpin` stays. Nothing in the notes folder changes shape: an Agent Log
keeps its `## Chats`, `## Questions` and `## Saved` sections.

**augi-ui: `＋ new task` moves the chat onto the new task.** A standalone task
is the chat starting something of its own, so the task becomes the chat's
anchor as it is made and the draft button carries its context at once; before,
the chat stayed on the old anchor until `anchor on it` was pressed. `＋ sub-task`
is unchanged: the chat stays on the anchor the sub-task belongs to.

**augi-ui 0.14.0: a chat knows its anchor.** Until now only a prompt drafted
in the pane told the chat which note it was working on; an anchor picked or
carried over in the pane was invisible to the model, so "update the task
note" made it search or guess. Now the first prompt you send on an anchor
carries a short block for the model, out of your sight: the note and its
path, its Agent Log, today's note, and where writing goes (the Agent Log; your
note's Journal only when you ask). It is sent once and again only when the
anchor changes, after a compaction, or when the day's note is a new one. It
asks for nothing by itself. Turn it off with `tellChat: no` (⚙️ Setup, *tell
each chat its anchor*).

The augi-ui entries below ship together as **augi-ui 0.13.0**
(`/plugin update augi-ui`). Two things to do once after updating: if ⚙️ Setup
shows `✗ task template`, press `use the current template`; and set a
`new task folder` there if Setup warns that none is set.

**A new lens: `overview`.** It answers "what is open across everything I am
working on, and what is next?": it reads the board and every anchor's Agent
Log and returns each anchor's open chats, open tasks and next step, with the
three next steps on top. It is an engine lens (`openaugi init` copies it;
an existing vault gets it from `src/openaugi/templates/lenses/`), run from
the lens list like any other.

**augi-ui: chats are free, tasks are earned.** Splitting a task into parallel
chats used to mean a note, a board line and an anchor switch for each. Now a
chat on the anchor is enough: nothing is written for it but a line in the
anchor's Agent Log, titled by its first prompt. In the log a finished chat is
marked `(done)`; logs that say `(hidden)` read the same. `＋ sub-task` and
`＋ new task` are unchanged. (0.13.0 also shipped a `＋ child chat` button and
a **Chats on `<anchor>`** card with `done` and `→ task`; 0.15.0 removed them.)

**augi-ui: a new chat starts on your last anchor.** Opening a chat no longer
begins with picking an anchor: it starts on the one last chosen in that
working folder, and the Anchor card says so with `keep`, `change` and
`no anchor`. The chat is written to the anchor's Agent Log with its first
prompt, not before, so a chat you open and close leaves nothing behind.
Every anchored chat is now titled in the log by its first prompt (a pane
draft's instruction, else the prompt's first line) instead of staying `chat`
until a draft named it.

**augi-ui: today's note in the You card.** The You card now holds your
context, the board and today's note: `☀️ today's note` opens it, its first
five open checkboxes are listed, and a `+ log` field adds `- HH:MM text` to
it. A scratchpad entry gets `→ today`, and the note goes into every draft
unless you untick it. With Obsidian's daily notes it works with no setup: it
reads the folder and name format from `.obsidian/daily-notes.json`, and with
no folder named there it uses Obsidian's default new-note folder, as Obsidian
does. Otherwise set `dailyNote` to a path with the date in it,
`Daily/{{date:YYYY-MM-DD}}.md`, and `dailyHeading` to the heading logged
lines go under. `dailyNote: none` turns it off. When there is no note for
today, `＋ make today's note` makes it on your press, from Obsidian's daily
template when it names one, else empty; nothing is made by itself.

**augi-ui: a new task lands where you are working, and an old task template
is flagged.** A standalone task made from the pane used to become a card at
the end of the board's *first* column, whatever that column was. It now goes
to the end of the anchor's column, else of the new `taskColumn` setting, else
of the first; the just-made row names the column and has `open the board`.
Setup warns while no task folder is set (notes then go to the notes folder's
root). And because the notes folder's own `OpenAugi/AGENT/templates/Task.md`
wins over the built-in one, a folder set up before 0.4.3 kept making tasks
with an Agent Log section: Setup now flags that template and `use the current
template` replaces it, keeping the old file as a `.bak`.

**augi-ui: fewer buttons, one place to type, and you above Setup.** A pin
row is now the pin, `open` and `✕ unpin`: `link` and `→ everywhere` are gone
(pin for every chat from the Context card), and the card says what the tick
means. The Anchor card no longer repeats the pins as a row of buttons. The
`?` question field and `aside` are gone: type it on the scratchpad and press
`→ ask`. Questions an agent wrote in the Agent Log still list, with `done`.
The second section is now **Always** and opens with a You card: your season
line, `✏️ my context` and `📋 the board`, which used to sit inside Setup.

**augi-ui: the pane opens in desktop chats, the scratchpad keeps what you
type, and file paths are short.** Three fixes from a day of use. The pane
never opened by itself in the desktop app or the editor, because those start
a session before any window exists; it now opens when the window attaches,
once a session. Text typed in the scratchpad and not yet kept survives a
click away, a redraw and a reload. *Files this chat touched* shows a file's
name and at most the two folders above it. Typing in a field is no longer
counted by the usage log; only the submit is.

**augi-ui: every section folds, defaults move to Setup, and pins have two
scopes.** The two sections and each card in the pane now fold from their
title. The three things every draft carries (the anchor's notes, the context
note and board, a search of the notes) are no longer rows in the Context card:
they are checkboxes under Setup → *What goes into every draft*, and the card
names the ones that are on in one line. An anchor's pins move to their own card
in This chat; the Context card under Anywhere keeps a second list that goes
into every chat's draft whatever its anchor (`→ everywhere` moves a pin there,
search hits and recent sessions offer both). See `docs/reference/augi-ui.md`.

**augi-ui: a local usage log.** The pane now counts which of its controls
you press: one JSON line per press, submit and sent draft in
`~/.openaugi/usage/augi-ui.jsonl`, naming the control only (never a note, a
path or what you typed) and never leaving the computer. `/augi usage` prints
what you used in the last 30 days and what you have never pressed. It is on by
default; turn it off under Setup → *count which controls I use* or with
`trackUsage: no`. A control added later is counted automatically.

**augi-ui: a tidier pane.** Card and section titles are text with a small
`hide` / `show` button at the right, list rows keep their actions lined up at
the right edge, indentation and spacing come from the layout instead of spaces
and `|` characters in labels, and secondary actions are dimmed.

## 0.4.3 — 2026-11-09

**Upgrading:** `pip install -U openaugi` (or `uv tool upgrade openaugi`). If
interactive `openaugi init` crashed for you at the search question, this is
the fix. The pane ships as augi-ui 0.12.0: `/plugin update augi-ui`, then see
`docs/reference/augi-ui.md` for the new task buttons, scratchpad, files card
and Setup options.

**Fix: `openaugi init` crashed at the search question on typer 0.29.** That
release vendored click, and its prompt no longer accepts a `click.Choice`, so
the interactive setup died with an assertion error as soon as it asked you to
choose a search mode. The menu now checks the answer itself and asks again on
anything off the list, which works on every typer version and drops the
undeclared `click` import. Flags-only setup (`--yes`) was not affected.

**Security: lockfile bumps for seven flagged packages.** `uv.lock` moves PyJWT
to 2.15.1, mcp to 1.30.0, certifi to 2026.10.23, urllib3 to 2.8.0, filelock to
4.2.10, virtualenv to 21.15.6 and setuptools to 84.2.1 (plus `packaging` and
`python-discovery`, which the resolver moved with them). No range in
`pyproject.toml` changed. The PyJWT and mcp fixes matter when the MCP server
is served over HTTP; stdio was not exposed.

**augi-ui: the anchor belongs to the chat, and what the chat makes sticks to
it.** A new session opens with no anchor; picking one records the chat in that
anchor's Agent Log straight away (the "put this chat in the Agent Log" button
is gone). Artifacts the chat publishes are pinned to the anchor ticked,
including ones published before the anchor was picked, and the newest three
show as buttons beside Human Notes and Agent Log. The Project context card
lists artifacts first and loses its hotkeys except `n`.

**augi-ui: a new task or a sub-task from a chat.** Two buttons in the Anchor
card, `＋ new task` and `＋ sub-task of <anchor>`, each opening a title field
with a cancel (no file-creating field is left open). The title may carry a
Jira key (`PROJ-123`) or issue link. A new task is standalone: no `Up:`, a card
at the end of the first column. A sub-task gets `Up:` to the anchor, goes on
the board as a linked checkbox under the anchor's card, and has the parent
pinned in its Agent Log. Notes land in the one flat `taskFolder` (empty = the
notes folder root). Creating never moves the chat's anchor or touches the
prompt box; a "just made" row offers open, define here (an unsent draft to
fill Outcome and Verify), copy for a new chat, anchor on it, and dismiss. A
linked sub-item can be picked as an anchor, and a board sub-item or Next
checkbox that links a note is a button that opens it.

**augi-ui: link an anchor to Jira, optionally.** Off until a Jira MCP server is
found among the session's tools or one of the new settings `jiraProject`,
`jiraSite`, `jiraServer` is set. Paste a key or issue link to write `jira:` on
the anchor's note (`unlink` removes it); `🔗 KEY` opens the issue. `find in
Jira` and `↑ update Jira` only draft prompts: the chat searches, links, or
posts a status comment with whatever Jira tools it has, and only after the
user sends the prompt and confirms. A `jira-update.md` lens replaces the
built-in update wording. The pane itself never calls Jira.

**augi-ui: a scratchpad per chat.** Notes to self that live with the session;
`→ notes` appends one to the anchor's own note as `- HH:MM text` under that
day's heading in its Journal. This is the one place the pane writes the user's
note, only on their press.

**augi-ui: carry an anchor's context into a new chat, and ask a parked
question aside.** `⧉ copy it for a new chat` copies the context draft; sent in
a session with no anchor, it anchors that session and logs the chat, so a
fresh chat (a manager over the anchor's other chats, say) starts attached.
Each parked question has `aside`: it fills `/btw <question>` when the session
has that command, else it asks a fork of the chat and shows the answer under
the question, with `keep` (saved under the question in the Agent Log) and
`drop`. The Anchor card shows its links; outcome and the task list sit behind
one closed toggle.

**The task note template is plain sections: no frontmatter, no tags.**
`templates/Task.md` is now an `Up:` link, `### Outcome`, `### Verify` (how we
will know the outcome is reached) and `# Journal` with dated entries. The
`# Next` list and the Agent Log embed are gone: the Agent Log links the note,
so the note shows it as a backlink. augi-ui reads a task's outcome from its
Outcome heading (the frontmatter line still works for older notes), a new
task's draft asks the chat to fill Outcome and Verify, and a Jira key on a
note without frontmatter is a `Jira: KEY` line under `Up:` rather than a
frontmatter field. The PMOC template keeps its shape.

**augi-ui: the pane opens with each chat and follows its anchor.** A new
interactive chat opens the pane (`openOnStart`, `no` to turn it off). An open
pane re-reads the board, the anchor's note and its Agent Log when one of them
changed, checked every ten seconds and when a prompt is sent, so chats sharing
an anchor see each other's changes.

**augi-ui: the pane is two sections.** "This chat" has the anchor, its
questions and chats, and the scratchpad. "Anywhere" has the context picker
(renamed from Project context: it pulls from the whole notes folder), the
lenses and setup.

**augi-ui: files this chat touched.** Every file the chat writes or edits
(Write, Edit, NotebookEdit) is listed in the This chat section, newest first.
`open` opens a note in the note editor and any other file in the new
`fileEditor` setting (`vscode`, `cursor` or `system`). `pin` adds it to the
anchor unticked, as a link; pinned files and notes show as `📄` buttons in
the Anchor card.

**augi-ui: a leaner Agent Log, and a new lens opens in the editor.** The log
drops its title line and seen box and opens with a link to the human note, so
the note shows the backlink; the copy-embed button is gone. Older logs are
tidied the next time the pane writes them. `+ new lens` takes a name, writes a
skeleton file in the lens folder and opens it to paste the prompt.

## 0.4.2 — 2026-11-09

**A Light install keeps its own index fresh.** Before answering, an
`openaugi kb` call re-indexes the notes that changed when the index is over
a minute old: the same incremental ingest as `openaugi ingest`, about half a
second to a second on a vault of several thousand notes, so an agent reads
the vault as it is now with nothing running in the background. A burst of
calls pays it once and concurrent calls never both sync. It is skipped while
`openaugi up` runs, never fails a read, and launches nothing (new `zzz:`
lines are queued as `ingest` queues them). The first `kb` call on a vault
that was never ingested indexes it. Tune with `[kb] auto_sync` and
`sync_after_seconds`; `openaugi kb --no-sync` skips it for one call.

**A `zzz:` instruction can't become two tasks when two processes drain the
queue at once.** `up`, `ingest`, `tasks` and `kb` all turn settled `zzz:`
lines into task files; two of them reading the same queued entry at the same
moment could each write one. The drain now claims the entry in a single
compare-and-set update before writing, so exactly one process writes the task.
If writing the file fails after the claim, it is logged and not retried.

## 0.4.1 — 2026-11-09

**Upgrading from 0.3.x:** nothing to change. An existing config keeps working
as it is; a machine with `[tasks] auto_dispatch = true`, `openaugi up` and a
registered `openaugi serve` is a ⚡ Full install and runs exactly as before.
New CLI-only install: `openaugi init --search none --mode light`.

**`openaugi kb`: every MCP tool is a CLI command — the Light install.** An
agent can now use the whole knowledge base with no server and nothing in the
background: `openaugi kb get-context --query …`, `kb traverse --start-id …`,
`kb get-related`, `kb write-document --content - < note.md`, and every other
tool, with the same arguments and the same JSON as MCP. The commands are
generated from the MCP server's registry and run through `FastMCP.call_tool`,
so a new tool shows up with no CLI change and the two cannot drift (a test
fails if they do). `openaugi kb --help` is the agent's guide. Exit 0 is an
answer, 1 an error envelope, 2 bad arguments.

**`init`'s third question is now 🪶 Light or ⚡ Full.** Light (the default)
is the CLI only: no MCP server, no watcher, and `init` prints the line to
paste into your agent's CLAUDE.md. Full is `openaugi up` plus `openaugi serve`,
and launches agents on `zzz:`. Same config underneath (`[tasks]
auto_dispatch`). `--mode light|full` replaces `--tasks manual|auto`, which
still works.

**`docs/plans/` is gone; plans live in the user's notes.** The design
records, roadmap and master plan (with its STATUS / LEFT OFF header) are
removed and kept in git history. AGENTS.md and ARCHITECTURE.md no longer
point a new session at a master plan; the docs layout is two tiers,
`reference/` and gitignored `scratch/`. Code comments, tests and reference
docs that cited a plan now say it is in git history. The review-pass
Dashboard footer drops the design-record link.

**`openaugi tasks --all` works.** Bare `openaugi tasks` is `tasks list`, but
it rejected `list`'s options (`--all`, `--no-sync`, `--db`, `--path`). It now
takes them. Putting one before a subcommand (`tasks --all show 1`) is an
error, not a silently ignored flag.

**For contributors: hermetic tests and a release script.** The test suite
runs with an empty HOME, no `OPENAUGI_*` or API-key variables and colour off,
so a configured machine and CI see the same thing. `scripts/release.sh X.Y.Z`
pushes `main`, waits for CI on that commit, then tags; see
[releasing](docs/reference/releasing.md).

## 0.3.0 — 2026-11-08

**Upgrading from 0.2.x — two things change by default:**

1. `openai` is an extra. If your config uses OpenAI embeddings, install with
   `pip install "openaugi[openai]"` (from a checkout: `uv sync --extra openai`).
   A plain `uv sync` removes it.
2. `openaugi up` no longer launches agents unless `[tasks] auto_dispatch = true`.
   If your config already has a `[tasks]` table, add the key there — a second
   `[tasks]` header is invalid TOML.

Your `config.toml` is otherwise read as before; only `openaugi init` writes it,
and it now asks before replacing it and keeps a backup.

**`experiments/` moved out of the repo.** `embedding_research/` and the
archived knowledge-explorer now live in the private research repo (copied
from `3b42a0f`); nothing in the package used them.

**Dead code removed.** `openaugi explore` (it pointed at a moved experiment
and pip-installed unpinned packages at runtime), `cluster-explore-within`, the
archived knowledge-explorer app, `pipeline/vault_render.py`, the unused
content-only embedding writer, `scripts/plot_umaps.py`,
`scripts/purge_worktree_blocks.py` and the `ollama` extra. All of it is in git
history. `cluster-explore` and `scripts/migrate_container_augi_id.py` stay.

**`openaugi init` is a guided, three-question setup.** Vault (with a note
count), search mode (keyword-only by default, or local / OpenAI embeddings,
showing which are installed), and task mode (manual by default, or automatic
via `openaugi up`). Re-running offers your current choices as defaults, and an
existing `config.toml` is only replaced when you confirm, with a dated backup.
`--vault/--search/--tasks/--yes` run it unattended. Code: `cli/setup.py`.

**Agents launch only when you ask, unless you opt in.** `openaugi up` no
longer starts Claude Code agents by default: set `[tasks] auto_dispatch = true`
(or pass `up --agent`) to keep the old behavior. Without it, `zzz:` still
becomes a task file and the new `openaugi tasks` command lists, shows and
launches them by hand, confirming each instruction first. `openaugi ingest`
now queues `zzz:` too, and a fresh database skips the `zzz:` lines already in
the vault instead of turning all of them into tasks.
`docs/reference/task-dispatch.md` § On demand.

**Embeddings can be off.** `[models.embedding] provider = "none"` runs
keyword-only: semantic searches answer as keyword searches with a note, and
ingest, the watcher and `get_context` skip vectors without warnings.

**`openai` is an extra, not a core dependency.** A bare `pip install
openaugi` no longer pulls in `openai` or `tiktoken`; install
`openaugi[openai]` (or `uv sync --extra openai`) to keep OpenAI embeddings or
the LLM judge.

**A board tick can carry a note.** `- [x] do - after Friday` and `- [x] no: not
now` used to be ignored silently, so a `do` never dispatched and a `no` was never
recorded. Text after a ticked label now counts as that answer's `reason`, merges
with any `aaa:` line, and stays on the rewritten line. Routing and echo boxes are
unchanged. A `do` on a board older than the key's latest answer no longer
dispatches a second task.

**`openaugi init` no longer seeds saved queries.** The three query templates
(`dashboard-task-shelf`, `review-queue`, `today`) were never used in a real
vault; they move to `tests/fixtures/queries/`. Saved queries themselves
(`openaugi query`, `list_queries`, `run_query`, `/api/queries`) are unchanged.

**augi-ui, a Claude Code pane, lives in `augi-ui/`.** The plugin that sits beside
the chat — anchor on a board card, pick what the chat reads, run a lens, keep
an Agent Log per anchor — moved into this repo, and the repo is now a plugin
marketplace: `/plugin install augi-ui --marketplace bitsofchris/openaugi`, then
`/augi`. It drafts prompts only. See `docs/reference/augi-ui.md`.

**The PMOC and Task note templates ship, and the task file template is
`augi-zzz-task.md`.** The vault's `AGENT/templates/PMOC.md` and `Task.md` (an
`outcome:`, `# Next` checkboxes, `# Journal`, and a collapsed embed of the
note's Agent Log) are now engine templates, recognised by folder rather than a
`kind:` line, synced and copied by `openaugi init` verbatim. `pmoc.md` and
`augi-agent.md` describe the Agent Log companion in `OpenAugi/Agent-Logs/`;
`kanban.md` no longer names one user's board path. `task-template.md` is
renamed `augi-zzz-task.md` so it is not mistaken for the Task note template.

**The board's Short from today takes the `short` route.** A proposal whose
key starts with a route verb (`propose:short-<kebab>`) is written by the board
janitor exactly as `zzz short: …` is: `route:` / `repo:` / `remote_control:`
instead of the vault working dir, the route's brief as `## Task`, the proposal
text kept in `## Context`. Other proposals are unchanged.

**A `zzz:` verb can route to a repo, with Remote Control on.** The repos
note's frontmatter gains a `routes:` table next to `repos:`: a verb, the
repo it runs in, whether to start claude with `--remote-control`, and the
brief that becomes the task's `## Task` section. A `zzz` of the form
`zzz <verb>: <text>` (`zzz short: the GIL`) is written with `route:`,
`repo:` and `remote_control:` in its frontmatter; the watcher then starts it
in that repo under that brief (the augi-agent skill file stays out of the
prompt) and, when asked, with Remote Control under the task's title, so the
session shows up in the Claude app and at claude.ai/code and can be
continued from a phone. Unrouted instructions are unchanged.
`docs/reference/task-dispatch.md` § Routes.

**Hydration matches headings, not text.** The task watcher inserted its
`## Session` block before every occurrence of the string `## Results`, so a
task body that quoted `` `## Results` `` mid-sentence was split and got the
block twice; a body that mentioned `## Session` in prose got none. Both are
now matched as whole heading lines.

**Finished task sessions outlive the reaper by three days.** The hourly reap
no longer kills the tmux wrapper of a `status: done` task on the same tick it
finishes; it waits until the task file has been untouched for 3 days
(`DEFAULT_REAP_RETENTION`, passed as `reap_retention`). Before, a Sunday
weekly-reflection or system-janitor run was torn down within the hour and
could not be reattached. The conversation was always on disk; only the tmux
wrapper is affected.

**A cadence can name a time.** `at: HH:MM` and `on: <weekday>` in a lens's
`## Run` section anchor `every <period>` to the local clock — `at: 06:00`
fires at 06:00 on both sides of a DST change, `on: Fri` with `every 7d`
stays on Friday after a weekend asleep (one catch-up run, then the next
Friday). The zone is `[tasks] timezone` in config, else the system's. The
lens contract and `trigger:` are unchanged; a malformed anchor is logged and
the plain interval is used. Due lenses are written earliest anchor first, so
a 05:50 lens lands before the 06:00 board that embeds it.

**The lens ledger records the slot, not the tick.** A scheduled run that
fired late used to re-anchor its cadence to the late time, and the drift only
ever went forward. `last_run` is now the boundary the run belongs to, so a
late fire catches up to its own grid and a three-day sleep produces one
catch-up run, not three.

**Privacy guard.** `scripts/check_private_vocab.py` runs as a pre-commit
hook at commit, commit-msg and push time. It refuses any file or commit
message containing a word from `<vault>/OpenAugi/AGENT/private-vocabulary.txt`
— the list lives in the vault so the guard itself can never be the leak — and
any notebook with cell outputs, which is how vault text once reached the
history. Matches are printed masked. `docs/reference/privacy-guard.md`.

**`ping_stats.py` is generic.** The check-in counter no longer carries its
author's field names and value lists as module constants. It parses any
`- [HH:MM] <kind>: key=value …` line, takes the scheduled and on-demand kinds,
the target key, the free-text key and the "absent" words as flags
(`--scheduled`, `--ondemand`, `--target`, `--free`, `--absent`), and discovers
keys and values from the data; the vault lens that invokes it names the
vocabulary. `docs/reference/pings.md` is rewritten around the generic grammar,
and AGENTS.md carries the rule: mechanism in the repo, vocabulary in the vault.

**The engine / personal line, made executable.** Every file in the vault's
`OpenAugi/AGENT/` folder now declares `kind: engine` or `kind: personal`.
Engine files are the operating system anyone who installs OpenAugi runs; each
has a template twin written by the new `scripts/sync_templates.py` (personal
regions — `%% personal %%` … `%% /personal %%`, the user's own rulings — are
stripped on the way out), and `openaugi init` copies every template that
declares `kind: engine` instead of a hand-kept list. Personal files never ship.
Twenty-three engine files ship now, up from fourteen: `kanban.md`, `pmoc.md`,
`routing.md`, `snapshot-agent.md` and nine more lenses, and the shipped
`augi-agent.md` and `review-pass.md` are current with the vault again (the old
templates predated the checkbox review signal). `src/openaugi/agent_files.py`
carries the kind, the region stripping and the template walk;
`tests/test_agent_files.py` and `tests/test_sync_templates.py` cover it, and
`test_lens_contract.py` now requires `kind: engine` on every shipped lens.
`scripts/session_cards.py` takes its vault from the openaugi config instead of
a literal path.

**One write-back module for every janitor.** `pipeline/writeback.py` now owns
what the board, the echo log and the routing rows each used to define for
themselves: the `feedback-log.ndjson` path (spelled out in four modules), the
append and the tolerant ndjson read, the UTC timestamp, and builders for the
shared `- [x] label` / `aaa:` grammar. The vocabulary stays per-surface —
`done / not doing / someday` is the board's, the routing verbs are routing's —
so the builders take strictness as arguments instead of imposing one regex on
surfaces that genuinely differ (a board line is inside a callout; a routing row
is not). Behavior is unchanged; the existing janitor tests are the proof.
Alongside it, the prose the engine generates and the docstrings it ships no
longer name or gender their user, and `tests/test_impersonal_engine.py` keeps
it that way — the first commit of the decision brief *Where a Personal
Surface's Code Lives*, whose criterion is that the engine knows nothing about
whose vault it is.
**The review signal is a checkbox now, not a tag.** Every agent-written note
used to carry `#human-review`, and accepting it meant opening the note and
deleting the tag — enough friction that the queue grew to 263 notes. Notes now
open with `- [ ] seen`, and the review surfaces
(`OpenAugi/Inbox - Agent Review.md`, the Dashboard's `## Review queue`) run a
Dataview `TASK` query, so ticking the box **from the queue page** writes the
`[x]` back into the source note. One click, no file opened. `augi_log`,
`echo_janitor` and `routing_janitor` write the box instead of the tag, and the
agent templates say never to write the tag again. Existing tagged notes keep
their tag: a second, legacy `FROM #human-review` query runs alongside the new
one until that backlog drains.

**Two board bugs, both about respecting what he wrote.**

*One instruction, one task.* A block's id is the hash of its whole raw text, so
appending a sentence to the paragraph a `zzz` line sits in deletes the block
and inserts a new one — with the instruction byte-for-byte unchanged. Dispatch
read that as a brand-new instruction and fired again: on 2026-09-09 one
research `zzz` launched three agents over five hours. Dispatch now **carries
the ledger row forward** when a successor's zzz text is identical to a
predecessor that already dispatched — it inherits the row and the task file, so
nothing new is written, the running session is left alone, and the chain stays
intact for the next edit. A *changed* instruction is still a real edit and
still supersedes (ARCHITECTURE.md § ZZZ Dispatch).

*His note is not a receipt slot.* The board janitor used to overwrite the first
line of the `Notes to augi` section with `✓ noted <day>` and blank the rest —
destroying what he wrote, and worse, the receipt then made every later note on
that board look already-processed, so nothing he added afterwards was ever
logged. The section is now **read-only**: the janitor logs it and never edits
it, and the append-only feedback log is the read marker — a line already logged
for that board is not logged again, a line added later is logged on its own,
and legacy `✓ noted` receipts already on disk are skipped rather than treated
as a terminator (docs/reference/currency-board.md).

**One reading queue, and it is Readwise Reader.** `openaugi reading push` ships
notes carrying `reading_queue: true` in their frontmatter to Reader as
documents authored by augi — rendered to HTML, `location: later` so they never
jump your own saves, at most two a day. The `url` is fabricated and stable
(`https://augi.local/note/<sha8-of-vault-path>`), which is the whole trick: it
makes a re-push an in-place update rather than a duplicate, and it comes back
as `source_url` on every read, so `openaugi reading harvest` can take a
highlight, walk to its parent document, and append it to the note that produced
it under `## Read in Reader — <date>` — your marks on augi's text, next to the
original, one artifact per idea instead of a detached mirror in a reference
folder. `openaugi reading status` shows what is flagged, what has been pushed
and what came back. Both commands are manual and both are safe to re-run;
nothing is scheduled and no agent sets the flag automatically yet, because the
open question is not technical (docs/reference/reading-queue.md).

**The board harvests yesterday's chats.** Thinking that happens in a chat
window used to die there. Step 10 of the currency-board build now applies a new
**`chat-harvest`** lens over yesterday's Claude Code / Codex transcripts and
merges one `## Worth keeping` section into the board: at most one candidate
note, under 150 words, anchored on the user's own prompts rather than the model's
answers, with the coding layer excluded and the destination (new note, or an
append to a named note) already decided. `scripts/session_harvest.py` does the
extraction and no judging — one local calendar day, human turns only, harness
noise and subagent sidechains and trivial acknowledgements and augi's own
dispatched sessions dropped, the longest reply per turn attached as context
(`--day`, `--days`, `--json`). The offer reuses the existing two-box proposal
grammar, so the janitor and task watcher carry it with no new code: the full
note text lives in the `↳` brief and ticking `do` saves exactly what he read.
Zero candidates is the common answer, and the section is omitted when there
are none. Sessions themselves stay off the board — content only, never a
status line (docs/reference/currency-board.md § Chat harvest).

**The Augi Log is the routing surface.** Every new human daily-note block
gets one row under `## Routing`: up to three proposed homes (`extend [[X]]`,
`link [[X]]`, `file under [[X]]`, `new note`), each with a one-clause why,
plus the fixed `memory` and `hold` boxes and an `aaa:` line for anything the
boxes can't say. Proposals come from the block's own `aaa:` hint, its
wikilinks, and where the nearest older writing lives, with an optional
temperature-0 judge. Nothing is applied until the day's master box
(`- [ ] process this log`) is ticked; then ticked rows apply as chosen,
untouched rows take the bold suggestion when augi is confident (his hint or
link; retrieval only for DB-only verbs), otherwise `memory`, which writes
nothing. `extend` inserts the block into the target newest-first under a
dated heading, wrapped so `undo` removes exactly that. Every resolution lands
in `feedback-log.ndjson` with the proposal, the choice and the block's
features, and `route.load_priors` turns that history into a bounded nudge on
later proposals — only ever reordering augi's own guesses, never his links or
hints. `openaugi routing stats` shows the tallies and the logs still waiting.
This is the answer to "blocks getting lost" that the review pass and the view
notes never became (docs/reference/augi-log-routing.md).

**Board state is a projection, not a mutable file.**
`OpenAugi/Board/.board-state.json` had two writers — `board_janitor.py` and the
board-build agent session the lens invited to read it. On 2026-09-03 the
counters drifted: `appearances` jumped 1 → 3 on thirteen of sixteen items while
`last_seen` stayed put, which is arithmetically impossible for a two-day-old
board with two board notes, and it falsely tripped the "third board — do it or
say not doing" staleness flag on nearly every item. A state named `withdrawn`,
outside the janitor's vocabulary, showed which writer did it.

`rebuild_state()` now regenerates the whole file from two append-only sources
that already existed: the dated board notes (`appearances` and `last_seen` are
*counted* from these) and `feedback-log.ndjson` (every tick, with its reason).
`sync_board` appends and rebuilds; it never edits state in place. Delete the
file and it replays exactly — the corruption above would have been a non-event.
Unknown states are dropped on load with a warning, bare `done`/`not-doing`
retirements older than 90 days are pruned (the window is 72h, so nothing that
old is reachable), and anything `someday` or carrying a `reason` is durable.
The lens now states the file is read-only to the board build, and that a
withdrawn drift flag is prose rather than a state. Nine new tests, including a
regression for the exact counter corruption.

**Blocks know who wrote them.** Every data block now carries
`metadata.provenance`: `human`, `ai`, or `reference`, resolved at ingest from an
explicit `provenance/*` tag, then `[vault.provenance_rules]` path globs, then the
AI and `source/*` tag rules. `search` and `get_context` take `provenance=[...]`
in every mode; semantic retrieval drops `[retrieval] exclude_provenance`
(default `["reference"]`) unless the caller names a provenance, so a synced
podcast no longer returns as twenty near-identical hits. `openaugi
backfill-provenance` stamps existing rows. This came out of an analysis run
that quoted forty model-written reflections back to the user as his own
writing because nothing at the query layer could tell them apart
(docs/plans/query-provenance-and-dates.md).

**`get_context` takes filters.** `after`, `before`, `tags`,
`exclude_path_prefix`, `include_path_prefix`, and `provenance`, applied to the
candidate pool before rerank. "What was I thinking about X in March" is now one
call instead of a browse plus a grep.

**Undated notes take the file's creation time, not its last edit.** The last
date fallback read `st_mtime`, which stamped every later edit of an undated MOC
onto its blocks. `st_birthtime` is preferred where the OS has it.

**The currency board — the one surface that promises to be current.**
Everything else in OpenAugi is append-only truth that never claims to be
up to date; the board is the deliberate exception, which is what makes the
promise keepable. Built unprompted at 06:00 into
`OpenAugi/Board/<date> - Board.md`: where each thread left off, 1–2 concrete
next moves per lane, at most three items needing human judgment, and what
drifted — threads whose "active" status the user's own recent writing
contradicts.

The half that makes it survive is the answer channel. Every item carries
three checkboxes (`done` / `not doing` / `someday`) and an optional
`aaa: <why>` comment line. `pipeline/board_janitor.py` — a sibling of
`echo_janitor.py`, wired into the same watcher cycle — turns those ticks
into `OpenAugi/Board/.board-state.json`, appends signals to the shared
`feedback-log.ndjson` stream, and rewrites answered lines into
confirmations. The next board reads that state and **never re-proposes a
retired item**, honoring a `not doing` reason literally. Untouched items
are carried with an `appearances` counter, so an item on its third board
earns one plain staleness line instead of a repeated nag.

Scheduling adds no daemon: a launchd job runs `scripts/write-board-task.sh`,
which writes a task file the existing `task_watcher` picks up — so this does
not wait on the dormant `every <period>` lens-trigger gate. The intent lives
in a vault lens (`OpenAugi/AGENT/lenses/currency-board.md`), not in code.
Supersedes the mirror-only `morning-briefing` lens. See
[docs/reference/currency-board.md](docs/reference/currency-board.md).

**One `zzz` instruction now dispatches one task.** Editing a `zzz` line used to
fire it again: block identity is the hash of the raw text including that line,
so finishing a half-typed instruction is a delete plus an insert, and the
post-ingest hook saw a brand-new block with a brand-new instruction. Writing
one sentence in two passes launched two agents on it.

Dispatch is now queued through a `zzz_queue` ledger. A zzz block becomes a task
only after it has sat unchanged for `tasks.zzz_settle_seconds` (default 120), so
drafts abandoned inside that window never become tasks at all. Past the window
the draft has already launched, so `run_layer0` now reports the entries it
deleted and a rewritten instruction *supersedes* its predecessor — the old task
file is marked `status: superseded` and its tmux session killed, leaving the
final wording as the only one running. Dispatch is also idempotent across
restarts now: a block id dispatched once never dispatches again.

`SQLiteStore.delete_record` was added so the ledger prunes settled rows.

## 0.2.1 — 2026-08-21

**Dependency pins so the package installs.** `mcp>=1.0` was an open range and
`mcp` 2.0.0 shipped, which moves `mcp.server.fastmcp` and drops `readOnlyHint`
from `ToolAnnotations` — so a fresh install resolved to a version that does not
import. Now `mcp>=1.0,<2`; lift that bound with a migration, not by widening it.

`httpx` is also declared explicitly. It is imported directly by
`auth/cloudflare.py` and had been arriving transitively via mcp 1.x; under
2.x that transitive dep became `httpx2` and the import broke. Depend on what
you import.

0.2.0 was tagged but never published — the release workflow gates on the type
check that this failure tripped.

## 0.2.0 — 2026-08-20

The release where OpenAugi stopped being a retrieval library with a write
hook bolted on, and became a loop: capture → route by rule → propose the rest
→ a human answers.

173 commits since `v0.1.0`. The themes, not the commits.

### One query engine

Every deterministic read semantic moved out of the MCP layer into `query/`:
a serializable `QuerySpec` plus an engine, with **three thin adapters over
it** — MCP, a new HTTP `/api/*` on the same daemon, and the CLI. The wire
format is pinned by a 40-case golden harness, so an adapter can't drift from
the engine without a test saying so.

**Saved queries** are markdown files with a `QuerySpec` in frontmatter, with
`-14d` / `today` / `$review-mark` resolved at run time.

### The review pass executes rules; it proposes judgments

The pass used to infer where a block belonged — classify by taxonomy, route
to the most specific match, and put anything low-confidence in a queue. That
queue reached 24 open items containing five actual decisions, and stopped
being read.

Routing now fires on **three deterministic rules only** — an `aaa:`
instruction naming a container, a `[[wikilink]]` to a registered one, a tag
matching a registration. Anything else stays where it was captured. That is
the expected outcome for most blocks and is not a backlog.

Everything requiring judgment — a new note, a merge, a registration — becomes
a **proposal** that is not acted on until a human answers it.

### Records: three generic tools instead of eight bespoke ones

Workflow state (what a run did, what awaits approval) lives in a **collection
store**: `write_record`, `list_records`, `update_record`. A collection is a
name the caller picks; OpenAugi validates nothing and has no schema for it.

This replaced eight named tools — 30% of the MCP surface — added for one
workflow, one of which hardcoded a list of legitimate routing rules. **Schemas
belong in the caller's prompt, policy in the caller's config, only mechanism
in a tool.** `docs/reference/records.md` carries the test for whether a new
tool belongs at all.

MCP surface: 14 tools → 22, despite that removal.

### Recaps are rows, not files

A container's synthesis is a `write_recap` row read through `get_view`, with
staleness reported honestly. Per-container `View - *.md` files are retired —
they were a stand-in from before anything could render a recap.

`docs/reference/recap-spec.md` defines what one contains: only what scrolling
can't give you — cross-window patterns, contradictions, unanswered questions,
what's gone quiet. Not what-moved, not member lists.

### A document is named by `augi_id`, not by its path

Container identity no longer depends on where a file sits, so moving or
renaming a note stops orphaning its membership edges.

### `#layer/bronze` retired

It meant "the user demoted this block" — a salience flag wearing a layer's
name, which collided with a layer model where bronze is the untagged default.
Removed along with its retrieval down-weighting and `[layers]` config.

### Ops — read this if you run the daemons

**`openaugi up` no longer serves MCP.** It is the background service: ingest,
watch, dispatch. `openaugi serve` is the interface. They have opposite
cardinality and this is why they are now firmly separate commands:

- **`up` is singleton**, enforced by an advisory lock. Two watchers over one
  vault both dispatch the same `zzz:`, so one instruction becomes two agents
  racing over one database.
- **`serve` is per-client.** Every stdio MCP client spawns its own; it takes
  no lock and any number can run.

**If a client (Claude Desktop, Codex, an editor) is configured to launch
`openaugi up`, point it at `openaugi serve` instead.** Pass `--serve` to `up`
only for single-terminal use with exactly one client.

Also: the shipped `review-pass.md` template is generic again — it had picked
up references to one user by name.

### Other

- `include_path_prefix` — the mirror of exclude, so a pass can reach one
  folder inside an otherwise-excluded tree.
- `anchor_id`, `ingested_at`, and `routed_to` projected on every block
  summary, so callers resolve anchors and see membership without a second call.
- Task dispatch finds its repo map under `OpenAugi/AGENT/` as well as the
  legacy location; it had been silently resolving zero repos.
- Daily-note template header preamble no longer becomes a block.
