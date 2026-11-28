---
name: augi-ui
description: augi-ui, the Claude Code pane over an OpenAugi vault — a desktop sidebar section is the project and its one note the anchor (a board card where there is no sidebar), the section's chats and what waits on you, capture a task and start a chat on it, tell the chat which note it is on, keep this week's note and its workstreams in view, sync the week and the board from them, close out finished work, a line above the prompt, run lenses, and keep an Agent Log per anchor. Drafts prompts only; the user presses enter.
---

# augi-ui — the pane beside your agent chat

## When to use

You work with an agent (Claude Code, in the terminal or the desktop app) and
your projects, context and lenses live in a folder of markdown notes. augi-ui
keeps that folder one click away from the chat: pick what you are working on,
choose what the agent should read, run a saved lens, and see the chats and
questions that belong to that project.

It does not need the OpenAugi engine. With OpenAugi installed, chats can also
search the notes through its MCP tools.

## Install

```
/plugin install augi-ui --marketplace bitsofchris/openaugi
```

Then `/augi` opens the pane (and reloads it when it is already open), `/augi close`
closes it, and so does `✕ close` at the pane's foot. `/augi` says when the pane is
loaded but not shown (a narrow terminal, no surface attached).

## How it works

**Setup.** The first `/augi` walks through settings (stored by Claude Code, also
in `/config` under `augi-ui`; `/augi setup` runs it again):

| Setting | What it is | Default |
|---|---|---|
| `notesFolder` | The notes folder; Obsidian's known vaults are offered as buttons | — |
| `editor` / `editorCommand` | What opens a note: obsidian, vscode, cursor, system, or a custom command with `{file}` | `obsidian` |
| `fileEditor` | What opens a file that is not a note (code, docs outside the notes folder): vscode, cursor or system. A web page (`.html`, `.htm`) always opens with the system's own handler, which is the browser | `vscode` |
| `boardNote` | The Kanban note whose linked cards are the anchors | `Kanban.md` |
| `contextNote` | A note about the user and this season | `OpenAugi/AGENT/Slowly Changing Context.md` |
| `lensFolder` | One markdown file per lens | `OpenAugi/AGENT/lenses` |
| `logFolder` | Where Agent Log files used to be kept; read once per anchor to move each into its note (see **Agent Log**) | `OpenAugi/Agent-Logs` |
| `dailyNote` | Today's note, shown in the You card: a path inside the notes folder with the date in it (`Daily/{{date:YYYY-MM-DD}}.md`). Empty reads Obsidian's own daily-note settings (`.obsidian/daily-notes.json` for the folder and name format; with no folder named there, the default new-note folder from `.obsidian/app.json`, as Obsidian does); `none` turns it off | — |
| `dailyHeading` | The heading in today's note that lines logged from the pane go under (made when missing); empty adds them at the end of the note | — |
| `weekNote` | This week's note, shown instead of today's when set: a path with a date in it (`Inbox/{{date:YYYY-MM-DD}} - week.md`). The date may be any day of the week, Monday to Sunday; the pane makes Monday's. See **This week** | — |
| `weekHeading` | The heading in the week's note whose checkboxes are the week's workstreams | `This week` |
| `dayHeading` | The heading each day's logged lines go under in the week's note, its level as `#`s | `### {{date:YYYY-MM-DD}}` |
| `taskFolder` | The one flat folder every new task note goes to; empty is the notes folder's root (Setup warns while it is). Tasks are organized by their `Up:` link, never by folder | — |
| `taskColumn` | The board column a new standalone task goes to when the chat has no anchor, by its heading; with an anchor it goes to the anchor's column. Empty is the board's first column | — |
| `jiraProject` | Optional. The Jira project key or board (`PROJ`), quoted into the Jira drafts | — |
| `jiraSite` | Optional. The Jira site's base URL (`https://example.atlassian.net`), only to open a linked issue in the browser | — |
| `jiraServer` | Optional. The Jira MCP server's name as `/mcp` lists it; empty looks for a likely one | — |
| `lensPicks` | Lenses listed first, comma separated; empty lists all | — |
| `openOnStart` | `yes` opens the pane when a new interactive chat starts; `no` keeps it closed until `/augi` | `yes` |
| `stateLens` | The saved prompt (a lens name) a chat's own model is asked for the State card | `chat-state` |
| `stateAuto` | `yes` asks for a chat's state by itself after a turn, at most every ten minutes, and offers a chat with no anchor a task once; `no` waits for a press | `no` |
| `band` | `yes` shows one line above the prompt: this chat's anchor, what waits on you or comes next, and how many other chats in its section wait on you; pressing it opens the pane. `no` hides it. Off unless set to `yes` | `no` |
| `tellChat` | `yes` tells each chat's own model its anchor (the note, its Agent Log section, today's note) beside your next prompt, so "update the task note" needs no path; `no` keeps the anchor in the pane only | `yes` |

Each missing file can be created as a starter, pointed at an existing note, or
skipped. Starters are never written over an existing file.

**The pane.**

It opens with each new chat, once a session (turn that off with `openOnStart`,
or the switch under Setup): in a terminal when the session starts; in the
desktop app and the editor when their window attaches (`session.attach`),
since those start a session with no surface to draw on yet. A window that
reconnects does not reopen a pane you closed, and a headless run or a phone
joining opens nothing. **The pane closes from its own side too**: `✕ close`
(beside `↻ refresh` at its foot) and `/augi close` call `$.ui.close`, so closing
never depends on the app's close mark on the pane's frame, which in the desktop
app has not always reached the engine. An open pane follows its anchor's files: every ten
seconds, and when a prompt is sent, it checks whether the board or the anchor's
note changed and reads them again if so, so two chats on one
anchor see each other's pins and tasks without a refresh. **An update never
leaves an open pane empty**: when an update changes the shape of what the pane
keeps, the engine reads the old value as new and empty; a chat the pane had
already opened in loads again when its session restarts, and the load reads
each part (board, sections, anchor, week, Jira, lenses) on its own, so one that
fails leaves only its own part empty.

The pane has two sections. **This chat** holds what belongs to the anchor this
chat is attached to, in this order: the anchor card (with the anchor's pins
in it), the section's other chats (**Sessions**), the scratchpad, and the chat's state. **Always** holds what is not tied to one chat: the You card (the
season line from the context note, `✏️ my context`, `📋 the board` and today's
note: see **Today** below), the saved prompts, and setup. Setup holds paths
and switches only.

Both sections and every card fold: each title row ends in a `▾ hide` /
`▸ show` button, and a folded card keeps its count in the title.
Lenses and Setup start folded, everything else open. The fold state is kept for the
session.

Layout rules, so the pane reads the same on the terminal and the desktop
(where every Button, `plain` or not, is drawn as a native button): a title is
text, never a button; a list row puts what it is on the left and its actions
together at the right edge (the `line` helper); indentation is a Box's
`paddingLeft`, never spaces in a label; rows space their children with `gap`,
not divider characters; secondary actions (`unpin`, `done`, `drop`, `cancel`)
are `dimColor`.

- **Sections** (desktop app): the sidebar's own sections are the projects. The
  pane reads them through the app's tools (`ccd_sidebar` `list_sections`,
  `ccd_session_mgmt` `get_session self` and `list_sessions`; `sectionsNow`), so
  it follows how you file chats instead of asking per chat. **Each section
  stands for one note**, the one whose frontmatter says `section: <name>`
  (`sectionFrom`, `withSection`; found by one `grep` for `^section:` on load):
  the reusable context every chat in the section shares, with its outcome,
  `# Next`, pins, scratchpad entries and Journal. That note can be a card on
  the board and carry `jira:`, which is how a section links to the board and
  to Jira. **A chat filed under a section with a note, and anchored on
  nothing, is anchored on that note by itself** (on load). The anchor menu
  lists the sections, `● <section> · this chat → <note>`; one with no note yet
  opens to `＋ make its note` (a task note and card, as `＋ new task` makes
  them, with `section:`) or a list of the board's cards to link
  (`linkSection`). **The anchor and the section are apart**: the anchor is
  where everything is saved and pinned (pins, scratchpad, Next, State, close
  out), whatever section the note names; the section is where the chat's
  siblings are managed from (its default anchor, **Sessions**, the waiting count
  above the prompt). A chat on a note that names no section works the same,
  without the Sessions card. A chat filed in no section whose anchor's note
  names one gets `📂 file this chat under <section>`, which drafts the move
  (`fileChatDraft`); a chat filed in another section is left where you put it.
  **Under the sections the menu lists the board's cards too** (`Or a card on the
  board`), so a chat in no section, or one that should sit on another note,
  anchors as before; a choice by hand stays, since a section anchors only a chat
  that has none. **A
  mod can read the sidebar but not change it**: the app refuses
  `move_sessions` and `start_session` when a plugin's own code calls them, so
  those go through the chat's own model, on your enter. Where the tools are
  not there (a terminal, an older app), the menu is the board alone.
- **Sessions** (`🗂 Sessions · <section>`, under the anchor): the other chats
  filed under this chat's section, those whose last turn ended on a question
  to you first (`⏳`, with that question under it), then those working (`⚙`),
  then the rest, newest first, each with how long ago (`sectionChats`).
  Pressing one opens it by its app link. The app reports only whether a
  chat's process runs, so **each chat's pane records how its own turns end**
  (`recordTurn`, one `$.store` key per chat, `turn-<id>`): `works` when a
  prompt is sent, `asks` when the answer's last line is a question
  (`turnFrom`), `idle` otherwise. A chat with no record shows its last
  activity. The card is read on load and again at most every 30 seconds.
- **Anchor** (`a`): the section's note (see **Sections**), or where the sidebar
  can't be read a linked card from the board — a project or a task. The
  menu lists each card's linked sub-items (`\t- [ ] [[Child task]]`) indented
  under it, and any of them can be the anchor too: it anchors in its parent's
  column with `under <parent>` as its detail and no tasks of its own. A stored
  anchor that is neither a card nor a linked sub-item (a pasted draft named it,
  or it left the board) still anchors, bare, while a note of that name is in the
  notes folder; with no such note the pane shows no anchor. The
  anchor belongs to the chat session, and a reload or `claude --resume` of the
  session keeps it (`$.store`, keyed by session id). **A new chat does not
  start by picking one**. A forked chat starts on the anchor of the chat it
  was forked from: a fork opens with its parent's conversation, and the brief
  the pane sent the parent's model (see below) names the anchor, so the pane
  reads it there once (`anchorFromMessages`; a parent last told it has no
  anchor leaves the fork with none, and a parent never told, with `tellChat`
  off, is treated as any new chat). **Any other new chat starts with no
  anchor and writes no Agent Log**: picking one in a folder is that chat's
  choice, never the next chat's, so a task run or a quick question is not
  filed into whatever note was picked last (0.18.1; before it, every zzz task
  run in the vault was filed into the last anchor picked there). A fork's
  card says the anchor was carried over, with `keep`, `change` and `no
  anchor`. A headless fork is never given one, and neither is a fork whose
  parent's anchor names a note that is no longer on the board or in the
  notes folder; `no anchor` sticks for the session; a draft pasted from another
  anchor wins over one the chat only started on. A chat that is given its
  anchor this way is filed in the note's Agent Log with its first prompt, not
  before, so a chat opened and abandoned leaves nothing there. Every anchored
  chat is titled in the log by its first prompt: a pane draft's lens and
  instruction, else the prompt's first line (a slash command titles nothing).
  Choosing an anchor by hand records the chat at once, as `chat` until then.
  **The chat itself knows its anchor.** The pane's state is not something the
  model can read, so the plugin says it: the first prompt sent on an anchor
  carries a short block beside it for the model, not shown in the chat, naming
  the note and its path, where in it agents write (under `# Agent Log`),
  today's note when there is one, and the rule for writing: the
  section is the pane's and not a log to keep, so the chat adds a line under
  that heading only when the user asks to save something, and above it only a
  dated Journal entry, again only when asked. After that
  "update the task note", "log this" or "save this to the task" need no path.
  It is sent once, and again only when something changed: the whole block for
  another anchor or after a compaction (which may have summarized it away), one
  line when the day's note is a new one, and one line when the anchor is
  cleared. A slash command carries nothing. It goes beside a prompt, not into
  the system prompt, because a chat's system prompt stays as first sent and
  would not follow a change of anchor. It reads the session's stored anchor, so
  it works with the pane closed. `tellChat: no` (⚙️ Setup, *tell each chat its
  anchor*) turns it off. The card shows
  only the links (note, Jira; pins are in their own card below, not
  repeated here) until `▸ outcome and next (N)`
  is opened: then the card's detail, the note's `🎯` outcome, and its open
  sub-items and the note's `# Next` checkboxes as tasks; one that links a
  note (`\t- [ ] [[Child task]]`) is a button that opens it, which is the whole
  parent/child story: the child's `Up:` line points back. The `＋` field under
  them adds a task at the end of the note's `# Next` (`addNext`; with no such
  heading it makes `# Next`, before the Journal). **`▶` beside a task starts a
  chat on it**: it drafts a request for this chat's model to call
  `start_session`, briefed to read the anchor's note first, and to file the new
  chat under the section (`startChatDraft`). You press enter. A `jira:` key in the
  note's frontmatter shows as `🔗 PROJ-123` (see **Jira**). `p` opens the note,
  which holds the Agent Log too: there is one button and one file.
- **The line above the prompt** (the band): one row, where the eyes already
  are, for a chat whose pane has loaded this session: `⚓ <anchor>`, then from
  the chat's state (see **State**) `⏳ <what waits on you>` when its `Waiting on
  me` line says something other than no, else `→ <its Next line>`, then
  `● N chats wait on you` when other chats in its section ended on a question
  (`bandLine`). With no anchor there is no row, and none over a survey. Pressing it opens the pane. It is off
  by default: `band: yes` (⚙️ Setup, *a line above the prompt*) turns it on. It reads the State card's answer, so it says where the chat stands only
  once State was asked (by a press or `☐ auto after a turn`).
- **Close out** (`✓ close out`, in the Anchor card): when the anchor's work is
  done. The first press asks; `yes, close it out` then ticks the anchor's card on
  the board (its linked sub-item when it has no card of its own), ticks its line
  under the week's workstream heading when there is a week's note, and marks this
  chat `(done)` on its line in the Agent Log's Chats list. The chat keeps its
  anchor, so a wrap-up (`↑ update Jira`) still lands there. Nothing already
  closed is touched twice.
- **Chats.** A piece of an anchor's work gets a chat, not a note. A new chat
  starts with no anchor; pick the anchor (or paste a pane draft, or fork an
  anchored chat) and it is
  filed in the note's Agent Log, in the folded Chats callout, with its first
  prompt as its title, and its model is told the anchor. The pane keeps no
  list of those chats: the callout is the record of session ids, and the
  `overview` lens reads it.
  A line there is `- <when> · <title> · \`<id>\``; one ending in `(done)` (or
  the older `(hidden)`) reads as finished, which is the agent's or the user's
  to write.
- **New task** (`＋ new task`, in the Anchor card). A piece of an anchor's
  work is a chat, not a note: fork the chat and the fork keeps the anchor.
  There is no sub-task button (it made a child note per small piece, which
  scattered a few lines over many notes). No field that makes a file is open
  until the button is pressed: it opens a title field and `cancel`; an empty
  title or `cancel` makes nothing. A title may carry a Jira key or issue link at either
  end. The note goes into `taskFolder`, one flat folder whatever the anchor
  (hierarchy is the `Up:` link, never where the file sits; with `taskFolder`
  empty, the notes folder's root, and the toast says Setup changes it), from
  `OpenAugi/AGENT/templates/Task.md` in the notes folder (else a built-in copy
  of the shipped one: date and title filled, a `Jira: KEY` line under `Up:`).
  A new task is standalone: no `Up:` line, a top-level `- [ ] [[<title>]]`
  card at the end of the anchor's column (the chat is working there), else of
  the `taskColumn` setting, else of the board's first column. This chat's
  transcript is pinned in its Agent Log section and the
  board is read back into the pane. **A new task moves the chat onto it**: it
  is this chat starting something of its own, so the task becomes the chat's
  anchor, the chat is filed in its
  Agent Log, and the next draft carries its context. The prompt box is left
  alone. A `✓ just made` row says where on the board it went and
  offers: `open` (the note in the editor), `open the board`, `define here` (an unsent draft in this chat's box asking it to fill
  in the note's Outcome and Verify and keep the context under its `# Agent Log`
  heading, and with
  Jira on and no key typed to find the task's issue; a half-typed prompt goes to
  the clipboard first), and `dismiss`. The row is this chat's: `/clear` and a
  resume drop it. It never writes over a note that already exists.
  **The template.** The notes folder's own `OpenAugi/AGENT/templates/Task.md`
  wins over the built-in one (Outcome, Verify, Journal, Agent Log); Setup
  names which is in use (*yours* or *built-in*). A template from before the
  log moved into the note may still embed a log file under its `# Agent Log`
  heading: the embed is dropped from a note the first time the pane writes
  that note's log.
- **Jira** (optional): the pane never calls Jira itself, because Jira MCP servers
  differ in name and tools. It does the deterministic part and drafts the rest
  for the chat, which uses whatever Jira tools it has; nothing is created or
  posted in Jira until the user sends a draft and says yes. Jira is on when a
  Jira MCP server is found among the session's tools (`jiraServer`, else a
  likely name such as `atlassian` or `jira`), `jiraProject` or `jiraSite` is
  set, or the anchor already has a `jira:` key; otherwise the pane shows nothing
  about it. With an anchor: unlinked, paste a key or issue link into `🔗` to
  write the key into the note (one line, read fresh, on the user's press: a
  `Jira: KEY` line under `Up:`, or `jira:` in the frontmatter when the note has
  frontmatter), or `find in Jira` to draft a search that lists likely issues
  and links the one the user picks. Linked, `🔗 KEY` opens the issue when
  `jiraSite` is set, `unlink` removes the line, and `↑ update Jira` drafts a
  status update from the note, its Agent Log section included, shown first and posted as a comment
  only on a yes. A `jira-update.md` lens in the lens folder replaces that
  built-in wording.
- **Today** (in the You card, under Always): the note for today, found from
  `dailyNote` or, with that empty, from Obsidian's daily-note settings. The
  date in the path is written with Obsidian's tokens (`YYYY YY MMMM MMM MM M
  DD D dddd ddd`, `[text]` kept). With a note for today the card has
  `☀️ today's note` (opens it), lists its first five open checkboxes so the
  day's priorities stay in view, and follows the file: ticking one in the
  editor, or midnight passing, shows within seconds. `+ log` adds
  `- HH:MM text` to the note, under `dailyHeading` when one is set, else at
  its end. Whether the note
  goes into every draft is a box under Setup (see **Context**).
  **The note is made only on a press, never by itself**: with none for today
  the card says where it would be and has `＋ make today's note`, which writes
  it and opens it. It is made from the template Obsidian's daily notes name,
  when that file is there, with Obsidian's own placeholders filled (`{{date}}`,
  `{{time}}`, `{{title}}`; a scripting plugin's code is copied as written and
  not run); else empty. A note that exists is never written over. Like the
  scratchpad's `→ notes`, a logged line is the user's own words written on
  their press. With no daily note found and none set, the card says where to
  set one. A standup or a plan for the day is a lens the user writes that
  reads this note, not code.
- **This week** (in the You card, in place of Today when `weekNote` is set):
  one note per week instead of one per day. The pane looks for it under each
  day of the current week's name, Monday first, so it may be named for any of
  them. Its **workstreams** are the top-level checkboxes right under
  `weekHeading`, down to the next heading of any level (an indented checkbox is
  a detail of the one above; a box under a day's heading is not a workstream).
  The card lists them, ticked or not; one that links a note (`- [ ] [[Note]] ·
  this week's outcome`) is a button that opens it. A workstream that is done or
  no longer current is ticked in the editor; there is no separate dropped
  state, and sync reads a tick either way. The note grows a dated entry per day
  (`### 2022-01-05`, the user's own as much as the pane's): `+ log` writes
  `- HH:MM text` under today's (`dayHeading`), which may have words after the
  date, and makes it at the note's end when missing. The pane reads the note
  again whenever it changes. With no note for the week, `＋ make this week's note` makes
  Monday's, on the press only: `# <weekHeading>` with last week's open
  workstreams (and their indented lines) carried over, else one empty
  checkbox. Drafts and the chat's brief name the week's note instead of
  today's. The daily note is untouched: it stays the user's, the pane just
  stops showing it.
  **This week's linked workstreams come first in the anchor menu**, under the
  heading's name, so the anchors in reach are the week's, not every card.
- **Sync this week** (`⇅ sync this week (N)`, in the You card under the week's
  workstreams; `✓` when there is nothing to do; N counts what a press would look
  at): one button for the week, the board and the links, and it **writes
  nothing**. Workstreams may be plain checkboxes, and priorities may sit in a
  day's entry: nothing has to be linked or moved by hand first. A press reads
  the week's note and the board fresh (`syncWeek`) and drafts one prompt for the
  chat (`weekSyncDraft`) with every edit the week needs, as rows of one
  numbered table. The pane works out the sure rows itself: a plain workstream
  whose words are a note's name (a board card's, any case, else a note file's)
  to link as `- [ ] [[Note]]`; a card for each open linked workstream with no
  open card or linked sub-item (at the end of the `taskColumn` setting's column,
  else the first); a tick for each done one's open card. The chat resolves the
  rest: plain workstreams to match to a note (board first, then a search of the
  notes) or to propose a new task note for; open checkboxes in the day entries
  (`entryBoxes`), each to promote to the week's list or leave as that day's
  to-do; open cards that are not this week's, each done, archive or keep; and,
  with Jira on, linked workstreams whose note has no key. Nothing changes until
  the user answers `all`, row numbers or `none`; then the chat writes exactly
  what was agreed (links in the week's list, new task notes from the task
  template with their cards, ticks, Jira keys in the notes) and nothing else.
  With nothing to do the press only says so. A card kept is listed again on the
  next press: the pane remembers no answers.
- **Context**: what the next chat is told to read is the anchor's pins plus
  four things that go in without being listed, each a checkbox under Setup →
  *What goes into every draft*, all on by default: the context note and board
  (`m`), the anchor's note, today's note when there is one,
  and a search of the notes with OpenAugi.
- **State** (`📍 State · <when>`, in This chat): where this chat stands, in
  its own model's words, one state per chat. `↻ update` asks that model a
  side question over the conversation as it is (`$.model.fork`: no tools, the
  cached conversation re-read, nothing added to the chat or its transcript),
  and the answer, at most eight lines, shows in the card. With an anchor it is
  also kept in the note, under this chat's own entry in the folded Chats list,
  replacing what was there for this chat (`setChatState`): two chats on one
  task each have their own and never write over each other, and a chat
  resumed later shows what the note holds for it. With no anchor it stays in
  the pane. Nothing is asked unpressed unless `☐ auto after a turn` is ticked
  (`stateAuto`): then the end of a main-thread turn that answered asks, when
  this chat was never asked or not for ten minutes. Each ask is one more model
  call; one that gets no answer says why and is paced the same. **The question
  is a saved prompt.** `▸ prompt: <name>` lists the saved prompts to pick
  another (`stateLens`), and `edit prompt` opens the current one, writing
  `chat-state.md` into the lens folder from the built-in question first when it
  is not there. What is asked is the lens file's text under its frontmatter and
  title; the built-in goes by the last few turns and asks for four lines:
  Doing, Last, Next, Waiting on me.
- **Recall** was a card here (quiz me, blind grading, a due ladder, explain it
  back) and is retired: learning from a chat is a skill you run when you
  choose. A `## Recall` table already in a note's Agent Log is kept as written.
- **Task offer** (in the Anchor card, for a chat with no anchor):
  `💡 suggest a task for this chat` works out which task the chat belongs to
  and shows it as an offer; nothing is linked, made or written until a press.
  A Jira key in the git branch (`feature/proj-123-…`) that a note on the
  board carries settles it with no model call. Otherwise the chat's own model
  is asked the same way the State card asks, with the board's notes to pick
  from: it names one, or says none fits and titles a new task. A name that is
  not on the board is never offered. `link this chat to it` anchors the chat
  there; `make the task` makes a standalone task from the title (see **Tasks**:
  the chat moves onto it), with the branch's key when that key is in the
  `jiraProject` set; `not a task` turns the offer down. With `auto after a
  turn` ticked the offer is made by itself, once, after the first turn of a
  chat that has no anchor and has not said it wants none.
- **Pins** (`▾ 📌 pinned (N)`, in the Anchor card under the note button; it
  folds on its own and with the card): the one place to pin.
  The list is the anchor's own, kept in its note's Agent Log section:
  artifacts (listed first), notes, files, links and coding sessions. Paste a
  `[[note]]`, a file path or a link in the card to pin it. A new note the
  chat writes in the notes folder is pinned by itself; nothing else is: an
  artifact it publishes or a file it edits is pinned by pasting its link or
  path, or by asking the chat to add the line. A pin row is its name and `✕ unpin`: pressing the name opens the pin
  (a session copies its resume command; a file opens as below). Every pin goes into the anchor's
  drafts; there is no second state. **On the log a pin is a plain bullet**:
  `- [[note]] · why it matters`, or `- file: \`path\` · label` (also
  `session:`, `artifact:`, `url:`), so a line a chat adds there in that shape is
  a pin too, and any other bullet is a kept fact the pane leaves alone.
  **Unpinning ticks the line off** (`- [x] …`) instead of deleting it: it
  leaves the card and the drafts and stays on the log as a record, and pinning
  the same thing again turns the line back into a bullet where it was. A pinned
  note's row shows its name, then the reason after a `·` when the line gives
  one. With no
  anchor there is nothing to pin to and the card is not drawn.
- **Opening a file**: a markdown note in the notes folder opens with `editor`;
  a web page (`.html`, `.htm`) with the system's handler for it, which is the
  browser; anything else with `fileEditor`. A file that is gone says so.
- **Draft** (`n`, `💬 no prompt: just this context`, the first row of Saved
  prompts): fills the prompt with the context alone, no lens. Nothing is sent
  until the user presses enter. Since the chat is told its anchor (`tellChat`),
  most prompts need no draft, so it is no longer a button in the Anchor card;
  a lens press drafts the same context with its prompt. The context is that of
  the chat's anchor: a new task just made already is the anchor. The draft's
  `- Project [[<note>]]:` line names the anchor, so when it is sent in a chat
  with no anchor, that chat is anchored on it first and lands in the same Agent
  Log; a chat that already has an anchor keeps its own. A draft with the
  project context unticked names no anchor and attaches nothing.
- **Questions**: the pane has one place to type a thought, the scratchpad
  (below). A question an
  agent leaves in the Agent Log section stays there, as the line it wrote;
  the pane neither lists nor writes questions.
- **Saved prompts** (`l`): the pane's name for lenses, since the card is a
  row of buttons that each run a saved prompt; the files, the folder and the
  settings still say lens. Run one with the same context; `+ new prompt`
  takes a name, writes a skeleton file in the lens folder (never over one that's
  there) and opens it in your editor to paste the prompt.
  Every lens in the lens folder is listed; the `lensPicks` setting narrows and orders
  the menu. Lenses follow the OpenAugi lens contract (`OpenAugi/AGENT/lens-template.md`).
- **Usage log** (on by default; ⚙️ Setup → *count which controls I use* turns it
  off, as does `trackUsage: no`): one hook on `ui.press` and one on `ui.input`
  append a JSON line to `~/.openaugi/usage/augi-ui.jsonl` for every Button
  pressed and Input submitted in the pane (typing in a field is not logged), and one more (`draft-sent`) when a
  pane draft is sent. Nothing leaves the computer and there is no library: the
  line is appended by `sh`, so two chats can log at once. A line is
  `{ at, kind, what, lens?, anchored, surface }`: an ISO time; `press`, `input`
  or `sent`; the control's name; the lens's name when a lens was run; whether
  the chat had an anchor; `terminal` or `desktop`. `what` is the element's key
  with anything of the user's taken off (`card-<note>` is `card`,
  `pin-open-<kind>-<target>` is `pin-open`; `usageName`), so the log holds no
  note name, path, chat id or typed text. `/augi usage` prints the report, and
  Setup has `copy my usage report` and `clear the usage log`: counts for the
  last 30 days, lenses run, and every control never pressed in the whole log.
  **A new control is logged without any change**: its key is its name. When the
  key ends in something of the user's, add its prefix to `USAGE_PREFIXES`; add
  its name to `USAGE_FEATURES` either way, which `tests/test_augi_ui_usage.py`
  enforces by reading the Button and Input keys out of the source. SQLite was
  not used: the plugin has no database access, and the openaugi database is the
  notes index, rebuilt by ingest.
- **Scratchpad**: notes to self for this chat only, kept in session state (gone
  with the session). What is typed and not yet kept stays in the field: it is
  saved on every change, so a click away, a redraw or a reload does not lose
  it, and Enter turns it into an entry. An entry is its text with two small
  buttons under it: `→ save to notes` adds it to the anchor's own note as
  `- HH:MM text` under its `# Journal`, beneath that day's dated heading (made
  if missing), and takes it off the pad; `✕ drop` takes it off. With no anchor
  there is only `✕ drop` and the entries stay on the pad. That save, the You card's `+ log` and `＋ make today's note` and a Jira
  link are the only writes the pane makes above a note's `# Agent Log`
  heading: only on the user's press, only their own words.
- **Agent Log**: the last section of the anchor's own note, under
  `# Agent Log`. Everything above the heading is the user's; the section is
  what the pane keeps for the anchor, and it is not a log: a chat adds a line
  there only when the user asks to save something. Its shape:

  ```
  # Agent Log

  - [[A note]] · why it matters
  - file: `path/to/file` · label
  - a line the user asked a chat to save
  - [x] [[A note that was unpinned]]

  > [!abstract]- Chats
  > - 2022-01-05 09:30 · the chat's first prompt · `session-id`
  >   - as of 2022-01-05 10:40
  >   - Doing: what the chat is working on
  >   - Last: what the last few turns did
  >   - Next: the one next step
  >   - Waiting on me: no

  ## Recall
  | id | question | full answer | grades | due | mix-up |
  |---|---|---|---|---|---|
  | q1 | Why does the pane ask a fork? | the fork has the chat · it adds nothing | 2022-01-05 partial | 2022-01-06 | thinks the fork runs tools |
  ```

  The Chats callout is folded until opened (the `-` after the callout type):
  one line per chat and, indented under it, where that chat last stood, which
  is the one part that is replaced and never added to. It comes after
  everything else but a `## Recall` table (from the retired Recall card), which is last
  when there is one and holds only its table's rows. A line appended after
  either is moved up beside the others on the pane's next write, unchanged. The section
  ends at the next level-1 heading or the end of the note, and the pane makes
  it, at the note's end, on its first write. The pane changes nothing above
  the heading when it writes the log (`splitLog` / `joinLog`); its other
  writes to the note are a saved scratchpad entry and a Jira link, each on a
  press. **The log used to be a file of its own**
  (`<logFolder>/Agent Log - <note>.md`). The first time the pane reads or
  writes an anchor that still has one, what the file holds goes into the
  note's section (`withOldLog`): pins and kept lines, questions as the
  checkbox lines they were, each saved note as a `- saved: [[note]]` record,
  and the chats; an embed of the file under the note's heading is dropped.
  The file is then marked `Moved into [[note]] on <date>` under its
  frontmatter, never deleted, and not read again. With no note found for an
  anchor there is nowhere to keep its log: a pin says so and nothing is
  written.

## Developing

The authority is Claude Code's own guide to writing plugins, the built-in
`plugin-authoring` skill (ask Claude to load it). It ships with Claude Code and
matches the installed version, so it is not copied here. What it says, applied
to this folder:

- **Load the working folder.** `claude --plugin-dir augi-ui` in a terminal. The
  desktop app takes no flag: set `CLAUDE_CODE_PLUGIN_DIRS` to the folder's
  absolute path in the `env` block of `~/.claude/settings.json`, plus
  `CLAUDE_CODE_PLUGIN_DIR_WATCH=1` so desktop sessions reload on save
  (terminal sessions always do). Settings are read under `pluginConfigs`
  `augi-ui@inline`.
- **Check.** `claude plugin validate augi-ui` (manifest and module, as the
  engine reads them; run it at the repo root to check the marketplace file
  too), `claude plugin test augi-ui`, and `claude --debug` for any hook the
  engine skipped and why.
- **Type-check.** `tsc -p augi-ui`, against the types the engine writes to
  `augi-ui/.claude-plugin/types/` when it loads the plugin (git-ignored by
  the engine's own `.gitignore` there).
- **Before sharing.** The guide's secret scan over the folder, then a read of
  every shipped file for keys, internal URLs, other people's data or employer
  code. The repo's privacy hook also runs on every commit
  (`docs/reference/privacy-guard.md`).
- **Release.** Bump `version` in `augi-ui/.claude-plugin/plugin.json` and push
  `main`; an installed copy changes only with a new version or commit.

## Where the code lives

- `augi-ui/hooks/register.tsx` — the whole plugin: pure functions
  (settings, board, Agent Log, sessions, draft) and the Claude Code hooks and
  pane that call them.
- `augi-ui/hooks/register.test.tsx` — unit tests for the pure functions and
  mounted-pane tests for the flows. Run `claude plugin test augi-ui`.
- `.claude-plugin/marketplace.json` — makes this repo a plugin marketplace.

The pure functions are the part a future non-Claude interface (a standalone
terminal UI) would share; they move to their own module when that second
interface is real.
