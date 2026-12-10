<div align="center">

# Opyt

**Your attention is the context your AI is missing.**

[![License](https://img.shields.io/github/license/maimond123/Opyt)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/opyt?color=%2334D058&label=pypi)](https://pypi.org/project/opyt/)
[![Python](https://img.shields.io/pypi/pyversions/opyt)](https://pypi.org/project/opyt/)
[![Stars](https://img.shields.io/github/stars/maimond123/Opyt?style=flat)](https://github.com/maimond123/Opyt/stargazers)

[**Website**](https://useopyt.com) · [**Docs**](https://useopyt.com/docs.html) · [**Use cases**](https://useopyt.com/use-cases.html) · [**Compare**](https://useopyt.com/compare.html)

<a href="https://useopyt.com/opyt-demo.mp4"><img src="https://useopyt.com/opyt-demo-play.jpg" alt="Watch the 90-second Opyt demo" width="720"></a>

</div>

---

**Connect X, Substack, GitHub, blogs and arXiv/OpenAlex. Opyt reads your bookmarks, follows and subscriptions, pulls everything those people have published, and keeps pulling as they post, all searchable from your AI client.**

Every bookmark, follow and subscription was you deciding whose thinking is worth your time. Opyt pulls the full public archive of those people from X, Substack, GitHub, their own blogs and arXiv, and turns it into one SQLite file your assistant can search, read and count over. There is no new app and no chat UI. Your client calls the tools; your client's model does the reasoning, on the subscription you already pay for.

*If it is useful to you, star it. That is how other people find it.*

<a href="https://github.com/maimond123/Opyt"><img src="https://img.shields.io/github/stars/maimond123/Opyt.svg?style=social&label=Star&maxAge=2592000" alt="GitHub stars"></a>

---

## Why Opyt

I kept bookmarking posts on X, subscribing to Substacks, and saving papers I meant to read. Most of them stayed unread. I wanted that material where I actually work and learn, so Opyt turns the sources you already follow and trust into a library, keeps adding to it as they publish, and answers from it in the client you already use.

- **Nobody you did not choose.** Candidates are ranked off your own follows, Lists, subscriptions, bookmarks and likes. There is no recommendation model and no trending list. Zero hits is an answer: nobody you trust has touched the claim.
- **Your backlog is searchable on the first run.** Everything you saved before today comes in during setup. You are not starting from an empty store.
- **It grows on the days you never open it.** The people you track keep publishing, and Opyt keeps pulling what they post. To follow a topic, schedule your assistant to run `look` on it and save what is worth keeping with `hopper`. Catching up becomes one question: `search` with a date range and no query returns the newest items.
- **Full archives, not the three posts you bookmarked.** Confirm one person and Opyt finds where else they publish and pulls their posts, repos, essays and papers. A personal website it finds waits for your yes before anything is pulled from it.
- **Check before you build.** Search repos, papers and posts together: find out whether someone already built your idea, and what the people you follow learned trying it.
- **Share with a friend.** Grant each other access to your libraries, search both with one question, see whose collection each result came from, and revoke whenever you want.
- **Free of new subscriptions.** Reading and reasoning run on the AI client you already pay for, and Opyt calls no model at all: search matches your words.
- **One local SQLite file.** Your whole library lives in `~/.opyt/opyt.db`. No new app to open, no vault of markdown, no dashboard, no account. One background process, `opyt-worker`, runs the ingest jobs on a schedule; it opens no port and keeps only its own small job queue beside the store.
- **Any MCP client.** Claude Code, Claude Desktop, Cursor, Windsurf, Codex, or anything else that speaks MCP over stdio.
- **MIT licensed.** [Read the source](https://github.com/maimond123/Opyt).

---

## Quick start

### 1. Install

<details open>
<summary><b>Claude Code</b></summary>

```bash
# once per machine, if you do not already have uv
curl -LsSf https://astral.sh/uv/install.sh | sh

claude mcp add -s user Opyt -- uvx --from opyt@latest opyt-mcp
```

Or as a plugin, from this repo's one-plugin marketplace:

```bash
claude plugin marketplace add maimond123/Opyt
claude plugin install opyt@opyt
```
</details>

<details>
<summary><b>Codex and ChatGPT Desktop</b></summary>

Both read `~/.codex/config.toml`, so an install in one shows up in the other. Install `uv`, then add this table to that file with the absolute path `command -v uvx` prints:

```toml
[mcp_servers.Opyt]
command = "/Users/you/.local/bin/uvx"
args = ["--from", "opyt@latest", "opyt-mcp"]
startup_timeout_sec = 120
tool_timeout_sec = 120
```

The first start downloads Opyt, which takes longer than the default 10-second start limit. Restart the app and check `/mcp` lists Opyt.
</details>

<details>
<summary><b>Claude Desktop</b></summary>

Without typing anything: download [`opyt-install.command.zip`](https://useopyt.com/opyt-install.command.zip) and open it — it unzips to `opyt-install.command`. **Right-click that and choose Open**, not a double-click: macOS blocks a downloaded file until you approve it once that way. Terminal opens, asks which app to install into, and runs the two commands below for you. (It ships zipped because a browser download drops the execute bit, and macOS will not run a `.command` without it.)

Or run them yourself:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
# absolute path: uv edited your shell profile, not this shell
~/.local/bin/uvx --from opyt@latest opyt-install-client --claude-desktop
```
</details>

<details>
<summary><b>Cursor</b></summary>

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uvx --from opyt@latest opyt-install-client --cursor
```

This merges Opyt into `~/.cursor/mcp.json` beside whatever servers are already there, and copies the old file aside first. Running it twice changes nothing, and `--uninstall` removes the entry and leaves the rest; once no app still has Opyt set up, it removes the background worker too.
</details>

<details>
<summary><b>Windsurf</b></summary>

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uvx --from opyt@latest opyt-install-client --windsurf
```

Merges into `~/.codeium/windsurf/mcp_config.json`, backing up the old file first.
</details>

<details>
<summary><b>Anything else that speaks MCP</b></summary>

Install `uv`, run `which uvx` to get its absolute path, and add this to whatever the client calls its MCP config:

```json
{
  "mcpServers": {
    "Opyt": {
      "command": "/Users/you/.local/bin/uvx",
      "args": ["--from", "opyt@latest", "opyt-mcp"]
    }
  }
}
```

Use the absolute path, not a bare `uvx`. A desktop app spawns its servers with a minimal `PATH` that never sources your shell profile, so the directory uv's installer added to that profile does not exist as far as the process is concerned.
</details>

<details>
<summary><b>Let an agent do it</b></summary>

Paste this into the client you want Opyt in:

> Install the Opyt MCP server for this client, from useopyt.com/docs.html.
</details>

> `opyt@latest` and not a version, so a published fix reaches you on your next client restart with nothing to re-run. It is also not a bare `opyt`: `uvx` reuses its cached environment for a bare requirement and would never look for a newer build. Offline, `@latest` falls back to the copy you already have rather than failing to start.
>
> **A local install is macOS-only.** `onboard` installs the background worker, `opyt-worker`, as a LaunchAgent; there is nothing to run yourself. Every pull and import runs in it, so it is what makes anything arrive, including while your client is closed. It opens no port and starts at login, and if it is switched off or removed, the next `onboard` puts it back. Windows and Linux are not supported yet.
>
> claude.ai and ChatGPT can use the library your Mac builds, from any computer or phone. Say "connect Opyt to Google" in your local client, then add `https://api.useopyt.com/mcp` as a custom connector and sign in with the same Google account. There they search and open a published copy of your library, `look` outside it, save links, forget items, choose Oracles, share and make reader views; anything that changes the library is carried out on your Mac, at once when it is awake and otherwise when it is next on. Three things stay in the desktop app: setting up Opyt, connecting X or Substack, and reading a paper's full text. [Connector guide](https://useopyt.com/connector.html).

### 2. Say `onboard`

Restart your client. Opyt appears as twelve tools. Then:

```
you › onboard

⚙ onboard()

claude › Where do you already read? Pick one to start with:
         X, Substack, research (a researcher or a subject),
         or a blog or personal site.

you › X

⚙ onboard(source="x")

claude › A browser window opened at x.com. Sign in there and tell me
         when you're done.

you › done

⚙ onboard()

claude › You're set up. Your X bookmarks are importing, and 214 people
         from your follows, Lists and likes are ready to choose from.
         Want Substack too?
```

There is no key to get: Opyt runs free. It opens its own browser window at x.com or substack.com for you to sign in once, which is how it reads them, and nothing is ever pasted into chat. Connecting X imports your bookmarks and turns your follows, Lists and likes into people to choose from; Substack does the same with your subscriptions and saved posts. No X or Substack? Say `research` and name a researcher or a subject, or `blog` and name a site.

### 3. Say `oracle`

```
you › oracle

⚙ oracle()

claude › Your saves cluster around trade policy (212 saves), the power
         grid (164) and drug discovery (58). The people behind them:

         X
         Jason Furman — you follow, bookmarked 12, also on Substack
         David Roberts — you follow, in your Energy list, bookmarked 8
         Andrej Karpathy — liked 4
         + 38 more

         Substack
         Matthew C. Klein — you subscribe, saved 3 posts
         + 6 more

         Who do you want? And how far back should I pull their X posts:
         6 months, 1 year, or 2 years?

you › Furman, Roberts and Klein. Two years.

⚙ oracle(action="confirm", canonical_ids=[…], x_lookback="2yr")

claude › Added Jason Furman, David Roberts and Matthew C. Klein. Their
         posts are being pulled in the background.
```

Nobody is picked until you name them. Confirming returns at once, and the worker pulls each person's X posts as far back as you chose, plus what they publish elsewhere: their Substack, their GitHub repos and READMEs, their papers. A personal site Opyt finds for them is pulled once you say yes. Ask "how is it going?" and `oracle(action="progress")` says who is in. To add someone who is on none of your lists, give their @handle or any URL: `oracle(action="confirm", add_handles=["https://example.substack.com"])`.

---

## The tools

Twelve tools. Every argument, its type and default, what each call returns and what it costs are in the [full reference](https://useopyt.com/docs.html). The docstring on each tool in `mcp_server/` is the authoritative version of the same thing.

| Tool | Effect | What it does |
|---|---|---|
| [`onboard`](#2-say-onboard) | writes · re-entrant | Connects your sources and starts importing what you saved. |
| [`oracle`](#3-say-oracle) | writes | Screens the people your own signals already point at, adds people by handle or URL, and records what each is owed for the background worker to pull. Also ranks people by what they write, maps who you read by subject, and reports where each person stands. |
| [`search`](#find-something) | read-only | Ranked retrieval over the store, filterable by tag, kind, source, author and date. With a date range and no query, the newest items in it. With `count=True` and no query it [counts](#count-what-you-actually-read) over the whole store instead: by source, kind and author, over any date range. |
| [`open`](#find-something) | read-only · free | The full stored text of one atom, plus its live source URL. A paper is read in full from its open PDF, and an X post link the library lacks is read now from X; neither is saved. |
| [`hopper`](#keep-something) | two-phase · ingests | Takes a paper, repo, Substack post, article or X post link, works out which it is, and saves it as an atom. |
| [`look`](#follow-a-topic) | read-only · free | Searches X now, or Substack, arXiv, OpenAlex and GitHub when named, for one to three named things or a line of X search syntax, and saves nothing. |
| [`share`](#share-a-library) | two-phase · publishes | Shows you what is in your store, then hands you a link that lets someone search it, a link for an agent you run, or connects your own claude.ai and ChatGPT through Google. |
| [`accept`](#share-a-library) | single-phase · writes | Registers a library somebody shared with you, from the link they sent. |
| [`unshare`](#share-a-library) | two-phase · deletes | Cuts off one reader, disconnects your own claude.ai and ChatGPT, or cuts off every reader and deletes the served copy. |
| [`reader_view`](#read-it-on-one-page) | publishes | Opens the sources behind an answer in reader view: one private page with each in full, that you can read on any device, comment on or pass on. It is kept until you take it down, and your Mac keeps a copy. |
| [`reader_views`](#read-it-on-one-page) | read-only | Lists every reader view you have made, from your Mac or your phone, with its sources and how many comments it has. |
| [`forget`](#stop-following-someone) | two-phase · removes | Removes atoms and their references, ends one Oracle subscription, or drops one of an Oracle's other sources, keeping their atoms unless `delete_atoms` asks to delete what their own sources brought in. |

The server owns only the last segment of each name. A client that namespaces adds its own prefix, so `search` reaches Claude Code as `mcp__Opyt__search`. Every tool returns a JSON object.

`search` and `open` are the LLM-free retrieval core: they return data and your host model does the reasoning. They are also the only two that take `kb=`, which reads [a library someone shared with you](#share-a-library).

---

## Examples

### Find something

```
you › Are tariff price effects one-off or recurring?

⚙ search("tariff pass-through prices")
⚙ search("tariffs inflation persistent")

claude › Three of your own sources speak to this. The closest is a post
         you bookmarked yourself in June:

   Jason Furman      x post   2026-06-11   you saved it      3 of 3 words
   Matthew C. Klein  essay    2026-05-04   an Oracle's post  3 of 3 words
   Nick Timiraos     x post   2026-04-22   an Oracle's post  2 of 3 words

you › What does the Furman post actually say? It links a paper.

⚙ open("x:1933…")
⚙ open("paper:DOI:10.3386/w3…")

claude › Furman argues the 2025 tariffs raised the price level once,
         not the inflation rate […]. The NBER paper he links finds
         pass-through of about 60% within six months […].
```

`search` matches words, not meaning, so your assistant turns a question into a few short searches in the words a source would use. It is a router, not an answer: each hit is a card with a link, plus `matched`, how many of the query's words it holds. `open` returns the full stored text before your assistant asserts what a source says. A paper is stored as its abstract, and opening it reads its full text from its open PDF into that answer, without saving it. Ranking is pure relevance, BM25 over each item's words, with no trust or popularity re-rank on top.

### Follow a topic

```
you › Every morning, look for anything new on Boltz-2 and rentosertib,
      and save what is worth keeping.

⚙ look(names=["Boltz-2", "rentosertib"], days=1)

claude › Two results name the thing and say something new. I saved them
         with hopper and skipped the rest.

you › What did Karpathy say about it on X this week?

⚙ look(x_search="from:karpathy Boltz-2", days=7)
```

`look` takes one to three names and keeps only results that name one, or a line of X's own search syntax (`from:`, `-word`, `min_faves:100`). It searches X unless you name Substack, arXiv, OpenAlex or GitHub, and saves nothing until you say so. Opyt follows no topic itself. Your client owns the schedule, such as a scheduled Claude session that runs `look` and saves what is worth keeping with `hopper`. A client that cannot schedule (Cursor, Windsurf, a Claude Desktop chat) cannot follow a topic; every other tool works there as usual.

### Catch up on what arrived

```
Friday · you ran nothing since Tuesday
you  › Anything new?

⚙ search(date_from="2026-12-02")

codex › Two things worth your time on grid costs: a paper on who pays for
        data-center load in retail rates, and a regional study of
        interconnection queue times that Jesse Jenkins linked. On drug
        discovery, the rentosertib Phase 2a write-up is out.
```

With no query and a date bound, `search` returns the newest items in that range, newest first by publication date, under the usual filters (`who`, `source_type`, `entry_mode`). Opyt does not remember when you last looked: your assistant picks the window.

### Count what you actually read

```
you › What have I been reading most since March?

⚙ search(count=True, date_from="2026-03")

cursor › 1,412 items since March. Most are X posts (968), then Substack
         essays (231), papers (147) and repos (66). The people you
         read most:

   Jason Furman        118
   David Roberts        97
   Matthew C. Klein     61
   Jesse Jenkins        44
```

This is a count over every item the filters match, in one pass, not an impression from what you remember saving. It breaks the total down by source, by kind and by author, and `who`, `source_type` and the other filters narrow it the same way they narrow a search.

### Keep something

```
you › Save this: arxiv.org/abs/2608.01144

⚙ hopper("arxiv.org/abs/2608.01144")
   kind: paper · not in your library yet

⚙ hopper("arxiv.org/abs/2608.01144", confirm=True)

claude › Saved "Marginal Cost Allocation for Large Flexible Loads",
         searchable beside everything else.
```

One sentence. No folders, no tags, no deciding where it belongs. The first call is a free preview that writes nothing and says whether the library already holds it; the second saves. A paper, a GitHub repo, a Substack post, an article or a single X post all work; a video or podcast link does not.

### Read it on one page

```
you › Put that answer and its sources on a page I can read on my phone.

⚙ reader_view(atom_ids=["x:1933…", "substack:2173…", "paper:DOI:10.3386/w3…"],
              title="Tariffs: one-off or recurring?", answer="…")

claude › Here it is: https://api.useopyt.com/p/…
         Your answer is on top, with each source in full below it.
```

A reader view is one private page with your assistant's answer and each source whole: posts and threads with their photos, full articles, a repo's README, a paper as its PDF. Anyone with the link can read it and comment, it stays up until you take it down, and `reader_views` lists every one you have made.

### Ask who writes about something

```
you › Who in my feed actually writes about interconnection queues?

⚙ oracle(action="candidates", query="interconnection queues")

claude › Jesse Jenkins and Tyler Norris write about it most, from a
         sample of their own posts. Shayle Kann has one post on it,
         which you saved. None of them is an Oracle yet. Add them?
```

`screen` ranks people by how strongly you vouched for them; `candidates` ranks the same people by what they write, and says whether that comes from a sample of their posts, a post you saved, or an Oracle quoting them. `oracle(action="map")` groups everyone you read by subject.

### Stop following someone

```
you › Stop following Nick Timiraos, and drop what he wrote too.

⚙ forget(oracle="Nick Timiraos", delete_atoms=True)

claude › This stops pulling Nick Timiraos and deletes the 212 posts
         Opyt pulled from him. Posts of his that you saved yourself
         stay. Go ahead?

you › yes

⚙ forget(oracle="Nick Timiraos", delete_atoms=True, confirm=True)
```

Every removal shows what it would do first. Without `delete_atoms`, what is already in the library stays; `forget(atom_ids=[…])` removes single items, and `forget(source="https://…")` drops one of an Oracle's other places while keeping the rest.

---

## What it reads

| Source | What comes in | Access |
|---|---|---|
| **X** | your bookmarks, in full; follows, Lists and likes as people to choose from; a tracked person's posts | your browser session |
| **Substack** | your saved posts, in full; subscriptions as people to choose from; a tracked writer's archive | your browser session |
| **GitHub** | a tracked person's repos and READMEs | public |
| **Blogs** | a tracked person's whole archive, found by feed or sitemap | public |
| **Papers** | a tracked researcher's publication record (ORCID or OpenAlex), a research venue's chosen subjects; stored as abstracts, read in full on `open` | public |
| **What `look` finds** | X, Substack, arXiv, OpenAlex and GitHub, searched now; kept only once your assistant saves it with `hopper` | your browser session for X, public for the rest |
| **A link you hand it** | a repo, Substack post, article or X post, saved in full; a paper, saved as its abstract | you |
| **LinkedIn** | posts and articles from the people you track | *coming soon* |
| **Aggregators** | Hacker News · Hugging Face · npm · crates.io · Stack Overflow · Product Hunt · Homebrew | *coming soon* |
| **Funding** | company and round data, asked by name | *coming soon* |

X and Substack are read through a browser window Opyt opens on this machine, which you sign into once. Opyt never reads your normal browser's sessions, and there is no API key and no password in chat.

---

## How it works

Content enters the store as **atoms**, Opyt's unit of stored content, one per post, repo or paper. Two independent paths put them there.

**Track a person.** `oracle` does it: `screen` browses candidates from your own signals, and `confirm` with `add_handles` adds anyone by X handle or URL (Substack, blog, site, ORCID, OpenAlex author page, research venue), with no preview step. A research venue comes back asking which subjects to pull. Opyt finds which of X, Substack, GitHub and a personal site that person actually publishes to and pulls from each: X as far back as you chose (six months by default, up to two years), the rest in full. A personal site waits for your yes. Candidate ranking is lexicographic: person-level acts such as a follow, a subscription or a List outrank content-level ones such as a bookmark or a like. A background rail keeps every tracked person's sources current without you asking again.

**Follow a topic.** Your assistant runs `look` on a schedule your client owns and saves what is worth keeping with `hopper`. Nothing is searched or admitted in the background.

Everything lands in one SQLite database at `~/.opyt/opyt.db`: atoms, their text, a full-text index over each item whole, the people behind them, your Oracles and the signals that made each person a candidate. The MCP server is the only interface, and it creates its own store on first use.

A resident process, `opyt-worker`, does the unattended work: refreshing tracked people's sources, pulling new X bookmarks, keeping a shared copy current, and running what claude.ai or ChatGPT asked to change. `onboard` installs it on macOS, and macOS starts it at login. It runs that work in one process with a loop per rate limit, each waiting on its own limit, so a source that stalls or is throttled never holds up the others or the server itself. The worker restarts itself every six hours, so a published fix reaches the background work too, not just the tools. Nothing is collected without it: pulls and imports run only in the worker, never inside the MCP server.

---

## How calls run

Opyt is free and MIT-licensed, and it calls no model: search matches words rather than meaning, and images are not read.

| | For | Access |
|---|---|---|
| **Your AI client** | every question, every answer, all the reasoning | your configured client |
| **X** | posts, timelines, profiles, threads | your OPYT-managed browser session |
| **Substack** | your subscriptions and saved posts | your OPYT-managed browser session |
| **Everything else** | papers, blogs, GitHub, public Substack posts, a link you hand it | public source access; a GitHub sign-in and an OpenAlex key are optional, and `onboard` offers both |
| **Opyt's service** | only what you share, connect to Google or put in a reader view | useopyt.com |

`opyt-keys --list` shows which credentials are set, never their values. `.env.example` documents each one.

---

## Share a library

`search` and `open` take a `kb=` argument that reads someone else's store instead of your own.

```
you › I need to pick an eval setup for retrieval.
      Has anyone already been through this?

⚙ search("evaluating retrieval quality", kb="ana")
⚙ search("evaluating retrieval quality", kb="ravi")

claude › Two of them have. Ana read the framework and its repo in March,
         and Ravi has the benchmark it is usually compared against.
         Nothing on this in yours.
```

Getting there is two sentences and no terminal. On your side:

```
you › share my library with Leo.

⚙ share()

claude › 2,876 atoms, mostly papers and X posts, from March 2024 to yesterday.
         The top authors are @karpathy, @hypersoren and @swyx. Sharing sends
         all of it, it lasts until you revoke it, and it stays current on its
         own. Go ahead?

you › yes

⚙ share(confirm=True, as_name="David", for_whom="Leo")

claude › Send Leo this: https://useopyt.com/invite#Kq7f...
```

On theirs:

```
you › someone sent me this: https://useopyt.com/invite#Kq7f...

⚙ accept("https://useopyt.com/invite#Kq7f...")

claude › Registered. Ask me anything and I can search David's reading too,
         with kb="David".
```

Publishing is self-service: no invitation and no account. The served copy updates itself every hour while your Mac is awake, whenever your library changed (every five minutes for the hour after you share or connect Google), and `share(refresh=True)` updates it at once. `unshare(reader="Leo")` cuts off one person and leaves the copy serving; `unshare()` cuts off everyone and deletes it.

The same tool covers the two other ways in. `share(to="agent")` gives a link to an agent you run that calls web addresses rather than MCP tools; it acts as you until you cut it off by name. `share(to="connector")`, or saying "connect Opyt to Google", ties the library to your Google account so your own claude.ai and ChatGPT can use it, and `unshare(reader="google")` disconnects them.

Under it, a push sends only the rows that changed since the copy that is being served, and the server applies it only if its copy is the one the change was cut against; otherwise the same push sends the whole copy instead. Both acts run from your assistant — `share` publishes and mints the invite, `accept` redeems one — and neither has a terminal command any more.

---

## Design principles

Three constraints hold across the whole codebase.

- **Distributable.** Nothing may assume a specific machine. Paths are derived at runtime from `sys.executable` and `Path(__file__)`, never hardcoded.
- **Client-agnostic.** The core and every knowledge tool run on any MCP client, not just Claude Code. Claude-Code-specific behavior is opt-in and never load-bearing.
- **Fail-safe.** A missing optional input degrades to an empty result, not a crash. A failed external call skips cleanly. It never writes partial state and never marks unfinished work done.

---

## Contributing

The install path above is for using Opyt. To work on it:

```bash
git clone https://github.com/maimond123/Opyt.git
cd Opyt
bash scripts/setup.sh   # venv, editable install
pytest tests/
```

`setup.sh` assumes a `python3` that already satisfies `requires-python >= 3.10` and does not check. A stock macOS `python3` is 3.9.6, as is the one `xcode-select --install` delivers. Read the header of that script before running it.

Issues and pull requests are welcome at [github.com/maimond123/Opyt](https://github.com/maimond123/Opyt/issues).

---

## License

MIT. See [LICENSE](LICENSE).

<div align="center">

Built with ❤️ in New Jersey

[**useopyt.com**](https://useopyt.com)

</div>
