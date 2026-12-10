# Discord Docs Agent

A **LangGraph agent** that helps developers build **Discord Activities** and follow the official **Discord developer tutorials**. It answers from the official docs with **RAG**, cites the source files, knows today's date, and can check Discord's **live status**.

| Tool | What it does |
|---|---|
| `search_discord_docs(query)` | RAG over the Discord Activities guides (`developers/activities/**/*.mdx`) and Tutorials (`developers/tutorials/*.mdx`) from [discord/discord-api-docs](https://github.com/discord/discord-api-docs) |
| `get_time(timezone)` | The current date and time |
| `check_discord_status()` | *(Bonus 3)* Live status of Discord's services from discordstatus.com |
| `search_discord_images(query)` | *(Bonus 1)* Screenshots and diagrams from the docs, indexed with a multimodal embedding model |

![Streamlit app](images/streamlit_app.png)

## Contents

- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Setup and running](#setup-and-running)
- [1. Chunking method](#1-chunking-method)
- [2. Chunk cleaning](#2-chunk-cleaning)
- [3. Embedding model](#3-embedding-model)
- [4. Vector DB and distance metric](#4-vector-db-and-distance-metric)
- [5. Sample questions and retrieved context](#5-sample-questions-and-retrieved-context)
- [6. The agent](#6-the-agent)
- [7. Agent traces](#7-agent-traces)
- [Bonus](#bonus)
- [Design decisions and what I learned](#design-decisions-and-what-i-learned)
- [Limitations](#limitations)

---

## Architecture

```mermaid
flowchart LR
    subgraph Build["discord_rag.ipynb (run once)"]
        A[18 .mdx files] --> B[Clean] --> C[Chunk<br/>heading + size cap] --> D[Embed<br/>nomic-embed-text-v1.5] --> E[(Chroma<br/>cosine)]
    end
    subgraph Agent["agent.py / app.py"]
        U[User] --> G[agent node<br/>Gemini + system prompt]
        G -- tool call --> T[tools node]
        T -- result --> G
        G --> R[Answer + sources]
    end
    E -. retrieve .-> T
```

| Part | Choice |
|---|---|
| Documents | 18 files: 14 Activities guides + 4 Tutorials |
| Chunking | Split by `##`/`###` heading + 1500-character cap, code blocks never cut |
| Embedding | `nomic-embed-text-v1.5` (768-d) via the Nomic API |
| Vector DB | Chroma, persisted to `chroma_db/`, **cosine** distance |
| Retrieval | Top 4, relevance cutoff **0.65**, split sections expanded |
| LLM | Gemini (`gemini-3.5-flash-lite` + 3 fallback models) via the Gemini API free tier |
| Agent | LangGraph: ReAct tool loop + checkpointer memory + summarization node + retry policy |
| Images *(bonus 1)* | 45 images: `nomic-embed-vision-v1.5` pixel vectors + caption vectors, two Chroma collections |

## Project structure

```
├── discord_rag.ipynb      # Deliverables 1-7: clean, chunk, embed, store, retrieve, plain RAG, the agent, traces
├── agent.py               # The agent as a module (used by app.py); `python agent.py` runs all sample questions
├── app.py                 # Bonus 2: Streamlit chat app
├── graph.png              # Deliverable 6: picture of the agent graph
├── traces.md              # Deliverable 7: tool calls, arguments and final answer per sample question
├── traces.json            # Same traces, including every tool's full result
├── chunks_preview.jsonl   # All 199 chunks with metadata (for inspection)
├── images_index.json      # The 48 image references found while cleaning (input for bonus 1)
├── images/                # Screenshots for this README (streamlit_app.png, streamlit_images.png)
└── requirements.txt
```

`data/` (the cloned docs), `chroma_db/` (the vector DB), `.env` (API keys) and `.venv/` are not committed.

## Setup and running

```bash
git clone https://github.com/<your-username>/discord-docs-agent.git
cd discord-docs-agent
git clone --depth 1 https://github.com/discord/discord-api-docs.git data/discord-api-docs
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Create a `.env` file with two free API keys ([Nomic](https://atlas.nomic.ai) and [Google AI Studio](https://aistudio.google.com)):

```
NOMIC_API_KEY=your_nomic_key
GOOGLE_API_KEY=your_gemini_key
```

Then:

1. **Run `discord_rag.ipynb`** (Run All). It builds `chroma_db/`, tests retrieval, and runs the agent on the sample questions.
2. **`python agent.py`** runs all sample questions from the terminal and rewrites `graph.png`, `traces.md` and `traces.json`. `python agent.py linked-roles` re-runs only one conversation.
3. **`streamlit run app.py`** opens the chat app at http://localhost:8501.

---

## 1. Chunking method

**Split by heading + size cap.**

1. **Split by heading.** Each page is cut at its `##` and `###` headings. `#` lines inside code blocks are ignored (in bash examples they are comments).
2. **Merge tiny sections.** A section under 200 characters is merged into the next one, so no chunk is a lone sentence.
3. **Size cap.** A section over 1500 characters is split, but **only between blocks**: paragraphs, lists, tables and code blocks are never cut. A single code block larger than the cap stays whole.
4. **Heading path.** Every chunk starts with where it came from, for example
   `[Configuring App Metadata for Linked Roles > Running your app > Configure your app (part 2/2)]`,
   and stores `source`, `title`, `section` and `chunk_id` as metadata.

**Result:** 199 chunks from 18 pages; 144 to 2,254 characters, average 849; **0 code blocks cut in half**; 4 chunks over the cap (each is one large code block kept whole).

**Why this method:**
- The docs are already organized by topic under their headings, so one section is one idea, which gives focused chunks that each answer one kind of question.
- The size cap keeps chunks precise: about 375 tokens each, so 4 retrieved chunks add roughly 1,500 tokens to the prompt. Without it, sections of `building-an-activity.mdx` (32 KB) are long enough to drown the relevant part.
- Code blocks and tables are never cut: the Linked Roles `.env` answer is a code block that must come back whole, and a cut table loses its column headers.
- The heading path puts the page topic into every vector ("Linked Roles" is in the chunk even if the paragraph doesn't say it) and tells the LLM where the text came from.
- **No overlap:** cuts only happen between paragraphs and every chunk carries its heading path, so overlap would only duplicate text.
- Considered and rejected: fixed-size chunks (cut code and steps in half) and semantic chunking (expensive, no benefit for 18 well-structured files).

## 2. Chunk cleaning

Mintlify `.mdx` files contain a lot of markup that is not content. Each page is first split into **code blocks** and **normal text**; **only the normal text is cleaned**, code blocks are kept exactly as they are.

| What | Count | What happens | Why |
|---|---|---|---|
| Line endings | all | `\r\n` → `\n` | Windows Git checkouts use `\r\n`, which breaks the patterns |
| YAML frontmatter | 18 files | Removed; `title` and `description` kept as metadata | Page info, not content; the title is added back to every chunk |
| MDX `import` lines | 7 | Removed (only outside code) | They load Mintlify snippets and icons. The 26 `import` lines **inside** code blocks are real JavaScript and are kept |
| Links `[text](/developers/...)` | 125 | → `text` | Relative URLs are noise for the embedder; the link text carries the meaning |
| Images `![alt](...)`, `<img>` | 48 | → `[Image: alt]`, path saved in `images_index.json` | The alt text still describes the step; paths kept for the image bonus |
| `<Card>`, `<Accordion>`, `<Step title="X">` | 84 | → **X** | Keeps the title, drops the markup |
| `<Info>`, `<Warning>` | 39 | → `Note:` / `Warning:` | Keeps the text inside, which often holds important rules |
| Other components (`CardGroup`, `Steps`, icons, `LinkButton`, `ManualAnchor`, `YouTubeEmbed`) | | Removed | Layout only |
| Placeholders like `<YOUR CLIENT ID>` | 4 | **Kept** | Part of the instructions |
| HTML codes `&lt;` `&gt;` | | → `<` `>` | Confuse both the embedder and the LLM |
| Code blocks | 76 | Kept exactly | Answers like `.env` variables and SDK calls live inside code |
| Whitespace | | JSX indentation stripped, 3+ blank lines collapsed | Saves tokens |

**Result:** 187 KB → 156 KB; no component tags left outside code except the intended `<YOUR ...>` placeholders. The notebook prints the Linked Roles page before and after cleaning.

## 3. Embedding model

**`nomic-embed-text-v1.5`** (768 dimensions), called through the **Nomic API**.

- The same model family used in the lab (`nomic-embed-text` in Ollama): open-source and strong at retrieval.
- Long inputs (up to 8,192 tokens), so even the largest chunk fits without truncation.
- **Task prefixes:** `NomicEmbeddings` embeds chunks as `search_document` and questions as `search_query`, which is how the model was trained to be used.
- The hosted API means no local GPU or download is needed.

## 4. Vector DB and distance metric

**Chroma**, persisted to `chroma_db/`, with **cosine** distance.

- Easy to run locally, and persisted to disk, so the documents are embedded **once**; `agent.py` and `app.py` only open the saved DB.
- **Why cosine:** text embeddings carry meaning in their *direction*, not their length, and cosine is the metric nomic-embed was trained with. **Chroma's default is L2**, so it is set explicitly with `collection_metadata={"hnsw:space": "cosine"}`.
- `similarity_search_with_relevance_scores` returns **1 − cosine distance = cosine similarity** (higher is more relevant).
- **Verified in the notebook:** for *"How do I call my backend API from inside an Activity?"*, Chroma's score (0.7113) equals the cosine similarity computed by hand with numpy (0.7113), and both vectors have length 1.000. Because the vectors are normalized, dot product would give the same values and Euclidean distance the same ranking.

## 5. Sample questions and retrieved context

The retrieval function used by the agent's search tool:

1. Top 4 chunks by cosine similarity.
2. **Relevance cutoff `MIN_SCORE = 0.65`**: chunks below it are dropped; if none are left, the tool returns `NO_RELEVANT_RESULTS`.
3. **Section expansion**: if a chunk is one part of a split section, all parts of that section are returned, in order.

Both rules came from the results below:

| Question | Best score | Correct page on top? |
|---|---|---|
| CSP | 0.727 | ✅ `building-an-activity` (Calling external resources), `networking` (Using External Resources) |
| Invalid Shard | 0.606 | ❌ unrelated chunks, as expected: the answer is not in the indexed folders |
| Linked Roles, turn 1 | 0.881 | ✅ the Linked Roles tutorial intro |
| Linked Roles `.env`, turn 2 | 0.730 | ⚠️ the right section, but only **part 1/2** |

- **Cutoff:** in-scope questions score 0.73 to 0.88; the out-of-scope question scores 0.61. A cutoff between them turns "4 unrelated chunks" into an honest "not covered".
- **Section expansion:** "Configure your app" was split in two by the size cap. Part 1 matched, but the complete `.env` block (with `COOKIE_SECRET`) is in part 2, which was not in the top 4. Expanding split sections fixes this: **small chunks for precise matching, the full section for complete context.** Checked in the notebook: Invalid Shard → `NO_RELEVANT_RESULTS` ✅, turn 2 context contains `COOKIE_SECRET` ✅.

> **Scope note (Invalid Shard).** The assignment indexes only `developers/activities` and `developers/tutorials`. The Gateway close code for Invalid Shard (`4010`, reconnect: no) is in `developers/events/gateway.mdx` and `developers/topics/opcodes-and-status-codes.mdx`, outside that scope. I kept the required scope, so the correct behaviour is to say the indexed docs don't cover it rather than answer from the model's memory.

The *Time only* and *No tool* questions need no retrieval. Below: the top 4 chunks for each docs question, and the full context the tool returned.

#### Docs only (CSP)

> My embedded web app inside Discord gets blocked by the browser's Content Security Policy whenever it tries to fetch data from my external backend API. Why is this happening and how do I fix it?

| Score | Source | Chunk (heading path) |
|---|---|---|
| 0.727 | `activities/building-an-activity.mdx` | Building Your First Activity in Discord > Step 5: Authorizing & authenticating users > Calling external resources from your activity |
| 0.719 | `activities/development-guides/user-actions.mdx` | User Actions > Open External Link |
| 0.709 | `activities/development-guides/networking.mdx` | Networking > Using External Resources (part 1/2) |
| 0.702 | `activities/development-guides/networking.mdx` | Networking > Security Considerations |

<details>
<summary><b>Full context returned to the agent</b> (5,003 characters, split sections expanded)</summary>

````text
Source: activities/building-an-activity.mdx (score 0.73)
[Building Your First Activity in Discord > Step 5: Authorizing & authenticating users > Calling external resources from your activity]
Before we call your backend activity server, we need to be aware of the Discord proxy and understand how to avoid any Content Security Policy (CSP) issues.

Learn more about this topic in the guides for Constructing a Full URL and Using External Resources.

---

Source: activities/development-guides/user-actions.mdx (score 0.72)
[User Actions > Open External Link]
Since Activities are sandboxed, your app will need to perform a command in order for users to launch any external links. Users will be prompted inside Discord whether or not they want to open the external link.

#### Usage
```javascript
import {DiscordSDK} from '@discord/embedded-app-sdk';
const discordSdk = new DiscordSDK(clientId);
await discordSdk.ready();
// Once the sdk has established the connection with the discord client, external
// links can be launched
discordSdk.commands.openExternalLink({
  url: 'https://google.com',
});
```

#### User Experience

[Image: external-link-modal]

Users will see a modal inside the Discord app notifying them whether or not they want to proceed. By clicking **_Trust this Domain_**, users will not see a modal for that specific domain again.

---

Source: activities/development-guides/networking.mdx (score 0.71)
[Networking > Using External Resources (part 1/2)]
Activities in Discord are "sandboxed" via a Discord proxy. This is done to hide the users' IP addresses as well as block URLs from known malicious endpoints. To achieve this, the Discord Developer Portal has a section for configuring URL Mappings for your application.

One edge-case of URL mappings is that third-party NPM modules or other resources may reference external (non-sandboxed) urls.

For example, if your application has an npm module that attempts to make an http request to https://foo.library.com, the request will fail with a `blocked:csp` error.

To get around this limitation there are several options to consider:

- Fork the library (to use mapped urls)
- Utilize a post-install utility such as patch-package
- Use our Embedded App SDK's `patchUrlMappings` API

In the above scenario, we recommend using the `patchUrlMappings` API, as it will allow a smooth transition from the non-sandboxed dev environment to the production environment.

This method call takes an array of "mappings" which will transform any external network requests to the mappings you've defined.

See the example below:

- In this example, imagine you have a third-party library which makes an HTTP request to foo.com
- In the developer portal, create a mapping like this: `/foo` -> `foo.com`
- Then in your code, when initializing the SDK, you will make a function call.

[Networking > Using External Resources (part 2/2)]
```javascript
import {patchUrlMappings} from '@discord/embedded-app-sdk';
const isProd = process.env.NODE_ENV === 'production'; // Actual dev/prod env check may vary for you

async function setupApp() {
  if (isProd) {
    patchUrlMappings([{prefix: '/foo', target: 'foo.com'}]);
  }
  // start app initialization after this....
}
```

Note:
Note: `patchUrlMappings` is modifying your browser's `fetch`, `WebSocket`, and `XMLHttpRequest.prototype.open` global variables. Depending on the library, you may see side effects from using this helper function. It should be used only when necessary.

---

Source: activities/development-guides/networking.mdx (score 0.70)
[Networking > Security Considerations]
#### Trusting Client Data

Do not trust data coming from the Discord client as truth. It's fine to use this data in your application locally, but assume any data coming from the Discord Client could be falsified. That includes data about the current user, their nitro status, their current channel, etc. If you need this information in a trusted manner, contact Discord API directly from your application's server, with the user token you received from completing the OAuth2 flow.

Furthermore, data coming from the Discord client is not sanitized beforehand.  Things like usernames and channel names are arbitrary user input.  Make sure to sanitize these strings or use `.textContent` (for example) to display them safely in your UI.

#### Using Cookies

To set a cookie for your activity to use in network requests through the proxy, make sure the cookie's domain matches your app's full `{clientId}.discordsays.com` domain. You will also need to explicitly set `SameSite=None Partitioned` on the cookie. `SameSite=None` is needed as browsers refuse to store or send cookies with higher restriction levels for any navigation within an iframe. `Partitioned` then limits the use of that cookie to only Discord's iframes.

Rest assured: other activities will not be able to make requests with your activity's cookie, thanks to the Content Security Policy (CSP) limiting requests only to your own app's proxy.
````

</details>

#### Docs only (Invalid Shard)

> What is the Gateway Close Event code for Invalid Shard, and can you reconnect?

| Score | Source | Chunk (heading path) |
|---|---|---|
| 0.606 | `activities/development-guides/multiplayer-experience.mdx` | Multiplayer Experience > Preventing unwanted activity sessions > Validating Proxy Request Headers (part 2/3) |
| 0.605 | `tutorials/hosting-on-cloudflare-workers.mdx` | Hosting a Reddit API Discord app on Cloudflare Workers > Code deep dive (part 1/2) |
| 0.605 | `activities/development-guides/multiplayer-experience.mdx` | Multiplayer Experience > Preventing unwanted activity sessions > Validating Proxy Request Headers (part 3/3) |
| 0.590 | `tutorials/hosting-on-cloudflare-workers.mdx` | Hosting a Reddit API Discord app on Cloudflare Workers > Code deep dive (part 2/2) |

**Returned to the agent:** `NO_RELEVANT_RESULTS: the indexed docs (Discord Activities guides and Tutorials) do not cover this topic.` Every score is below the 0.65 cutoff: the answer (close code `4010`) lives in `developers/events/gateway.mdx` and `developers/topics/opcodes-and-status-codes.mdx`, outside the indexed folders.

#### Both tools, turn 1

> What are Linked Roles in Discord?

| Score | Source | Chunk (heading path) |
|---|---|---|
| 0.881 | `tutorials/configuring-app-metadata-for-linked-roles.mdx` | Configuring App Metadata for Linked Roles |
| 0.766 | `tutorials/configuring-app-metadata-for-linked-roles.mdx` | Configuring App Metadata for Linked Roles > Trying it out > Acquiring the role |
| 0.748 | `tutorials/configuring-app-metadata-for-linked-roles.mdx` | Configuring App Metadata for Linked Roles > Registering your metadata schema |
| 0.733 | `tutorials/using-community-invites.mdx` | Using Community Invites > Understanding Community Invites Features |

<details>
<summary><b>Full context returned to the agent</b> (3,393 characters, split sections expanded)</summary>

````text
Source: tutorials/configuring-app-metadata-for-linked-roles.mdx (score 0.88)
[Configuring App Metadata for Linked Roles]
Linked roles are a type of role in Discord that requires a user to connect to 3rd-party services and meet defined criteria. A role's criteria could just include the user connecting to that service, but it's often more narrow—like having a verified account, having certain stats, or having more than a certain number of followers.

Apps can define their own role connection metadata, which admins can use to configure linked roles in servers where that app is installed. Apps must also set up an OAuth2 flow to allow users to authenticate and grant the required `role_connections.write` scope.

This tutorial walks through building a Discord app in JavaScript with linked roles support.

Note:
All of the sample code used in this tutorial can be found in the `linked-roles-sample` GitHub repo

---

Source: tutorials/configuring-app-metadata-for-linked-roles.mdx (score 0.77)
[Configuring App Metadata for Linked Roles > Trying it out > Acquiring the role]
To acquire your newly created role, click the server name in the upper left corner of the screen, and select `Linked Roles`. Click on your role, and it will present the opportunity to connect your account.

Note:
When you connect your account, one of the scopes requested in the OAuth flow is `role_connections.write`, which is required for an app to update a user's role connection information.

[Image: Connect accounts]

Click on the linked role criteria. This should lead to the Discord OAuth2 consent screen. Click `Authorize`, and then return to Discord.

[Image: Consent Dialog]

After returning to Discord, you should see your account granted the linked role.

[Image: Connected]

Finally, create a new private channel, and add the new linked role.

---

Source: tutorials/configuring-app-metadata-for-linked-roles.mdx (score 0.75)
[Configuring App Metadata for Linked Roles > Registering your metadata schema]
As a one-time step, you must tell Discord which metadata fields you are going to allow admins to use for linked roles associated with your app.

To configure connection metadata for your app, you'll call the PUT /users/@me/applications/<application_id>/role-connection method with application connection role metadata. In the sample app, this is handled in `src/register.js`, and can be run via the command line.

Go back to Glitch, click the **terminal** tab, and run the following command:
```
$ node src/register.js
```

[Image: Register Metadata Schema]

---

Source: tutorials/using-community-invites.mdx (score 0.73)
[Using Community Invites > Understanding Community Invites Features]
Community invites extend Discord's existing invite system with two powerful features designed for game integrations:

### Role Assignment
When using the API, the `role_ids` parameter lets you specify one or more Discord roles that will be automatically assigned when a player accepts the invite. No manual role management needed.

**Example use cases:**

- Giving roles to supporters
- Giving roles related to characters or achievements from your game
- Giving roles that have permissions to access channels

Note:
Once a user accepts an invite and receives the roles, those roles remain even after the invite expires or is deleted. You'll need to remove roles manually (via a bot or Discord's interface).
````

</details>

#### Both tools, turn 2 (search query)

> Linked Roles tutorial .env environment variables

| Score | Source | Chunk (heading path) |
|---|---|---|
| 0.730 | `tutorials/configuring-app-metadata-for-linked-roles.mdx` | Configuring App Metadata for Linked Roles > Running your app > Configure your app (part 1/2) |
| 0.720 | `tutorials/configuring-app-metadata-for-linked-roles.mdx` | Configuring App Metadata for Linked Roles |
| 0.683 | `tutorials/configuring-app-metadata-for-linked-roles.mdx` | Configuring App Metadata for Linked Roles > Trying it out |
| 0.670 | `tutorials/configuring-app-metadata-for-linked-roles.mdx` | Configuring App Metadata for Linked Roles > Trying it out > Acquiring the role |

<details>
<summary><b>Full context returned to the agent</b> (4,958 characters, split sections expanded)</summary>

````text
Source: tutorials/configuring-app-metadata-for-linked-roles.mdx (score 0.73)
[Configuring App Metadata for Linked Roles > Running your app > Configure your app (part 1/2)]
There's already some code in your `server.js` file, but you’ll need your app’s token and ID to make requests. All of your credentials can be stored directly in the `.env` file.

Warning:
It bears repeating that you should never check any credentials or secrets into source control. The getting started project's `.gitignore` comes pre-loaded with `.env` to prevent it.

First, copy your bot user’s token from earlier and paste it in the `DISCORD_TOKEN` variable in your `.env` file.

Next, navigate to your app settings in the developer portal, and navigate to OAuth2 -> General. Copy the Client ID and Client Secret for your application, and paste the values as `DISCORD_CLIENT_ID` and `DISCORD_CLIENT_SECRET` in your `.env`.

[Image: Configure OAuth2]

Now, we need to set the Redirect URL that will be used for our OAuth2 flow. Go back to Glitch, and click the `Share` button for your project. Copy the public live URL for your app:

[Image: Glitch Share]

Go back to the OAuth2 -> General tab in the Discord developer portal, and add a new redirect for your app using the Glitch URL and the `/discord-oauth-callback` route. Copy this URL, then paste it as `DISCORD_REDIRECT_URI` in your `.env`.

Go to the General Information tab in the developer portal, and scroll down to the `Linked Roles Verification Url` field. Paste the base URL to your Glitch app, add the `/linked-role` route, then save.

[Configuring App Metadata for Linked Roles > Running your app > Configure your app (part 2/2)]
Note:
For the Glitch project used in the screenshots, the verification URL would be `https://adjoining-crawling-yamamomo.glitch.me/linked-role`

[Image: Verify endpoint]

Finally, to generate a unique cookie secret, go back to Glitch, and click on the `Terminal` tab. Run the following commands:
```
$ node
crypto.randomUUID()
```

Copy the randomly generated UUID, and paste it into your `.env` as `COOKIE_SECRET`. Your `.env` should look something like this:
```
DISCORD_CLIENT_ID: <your OAuth2 client Id>
DISCORD_CLIENT_SECRET: <your OAuth2 client secret>
DISCORD_TOKEN: <your bot token>
DISCORD_REDIRECT_URI: https://<your-project-name>.glitch.me/discord-oauth-callback
COOKIE_SECRET: <random generated UUID>
```

---

Source: tutorials/configuring-app-metadata-for-linked-roles.mdx (score 0.72)
[Configuring App Metadata for Linked Roles]
Linked roles are a type of role in Discord that requires a user to connect to 3rd-party services and meet defined criteria. A role's criteria could just include the user connecting to that service, but it's often more narrow—like having a verified account, having certain stats, or having more than a certain number of followers.

Apps can define their own role connection metadata, which admins can use to configure linked roles in servers where that app is installed. Apps must also set up an OAuth2 flow to allow users to authenticate and grant the required `role_connections.write` scope.

This tutorial walks through building a Discord app in JavaScript with linked roles support.

Note:
All of the sample code used in this tutorial can be found in the `linked-roles-sample` GitHub repo

---

Source: tutorials/configuring-app-metadata-for-linked-roles.mdx (score 0.68)
[Configuring App Metadata for Linked Roles > Trying it out]
Now that you've built your app, let's give it a try both from the server owner and the user's perspective.

### Creating the linked role
To try out the app, we'll create a linked role in a server where you have admin permissions. Open up the **Server Settings**, select **Roles**, and click on `Create Role`.

Give the role a name, save it, then click on `Links`. Click the `Add requirement` button, and you should see your bot in the list of available Apps. Click on it, and you will see a setup screen where you can configure specific criteria for your role.

[Image: Verification Setup]

---

Source: tutorials/configuring-app-metadata-for-linked-roles.mdx (score 0.67)
[Configuring App Metadata for Linked Roles > Trying it out > Acquiring the role]
To acquire your newly created role, click the server name in the upper left corner of the screen, and select `Linked Roles`. Click on your role, and it will present the opportunity to connect your account.

Note:
When you connect your account, one of the scopes requested in the OAuth flow is `role_connections.write`, which is required for an app to update a user's role connection information.

[Image: Connect accounts]

Click on the linked role criteria. This should lead to the Discord OAuth2 consent screen. Click `Authorize`, and then return to Discord.

[Image: Consent Dialog]

After returning to Discord, you should see your account granted the linked role.

[Image: Connected]

Finally, create a new private channel, and add the new linked role.
````

</details>


### Plain RAG: without vs with retrieval

Section 7 of the notebook asks Gemini the same questions with and without the retrieved context:

- **CSP, without RAG:** plausible, but adds details that are not in the docs: an `x-discord-token` header, a whole CORS step, the menu name "Embedded App → URL Mappings" (the docs say **Activities → URL Mappings**), and `discordSdk.patchUrlMappings(...)` as a method (the docs import `patchUrlMappings` as a function). No sources.
- **CSP, with RAG:** only what the docs say (the proxy sandbox, the `blocked:csp` error, URL mappings, `patchUrlMappings` / forking / `patch-package`), citing `networking.mdx` and `building-an-activity.mdx`.
- **Invalid Shard, without RAG:** "4010, do not reconnect", from memory: right this time, but not grounded or citable, which is exactly the habit that produced the invented CSP details.
- **Invalid Shard, with RAG:** "The Activities and Tutorials docs I searched don't cover this topic."

## 6. The agent

![Agent graph](graph.png)

A LangGraph `StateGraph` (built in the notebook, section 9, and in `agent.py`):

| Piece | What it does |
|---|---|
| `State` | `MessagesState` (messages are appended by a reducer) + a `summary` field |
| `agent` node | Gemini with the tools bound, plus the system prompt: answers, or requests tool calls |
| `tools` node | `ToolNode` runs the requested tools; tool errors go back to the model instead of crashing |
| `tools → agent` edge | The **ReAct loop**: reason → act → observe → repeat (the CSP question searched up to 3 times) |
| `summarize` node | After 12 messages, older messages are compressed into a summary and removed (context management) |
| Checkpointer | `InMemorySaver` + `thread_id`: short-term memory per conversation, so turn 2 knows "that tutorial" |
| `RetryPolicy` | If every Gemini model is busy (503) or rate-limited (429), wait 15 s → 30 s → 60 s and retry the node |

**System prompt rules:** (1) for any Discord question call `search_discord_docs` and answer **only** from its results, citing the source files; (2) if it returns `NO_RELEVANT_RESULTS` or doesn't contain the answer, say the docs don't cover it; (3) use `get_time` for anything date-related, never guess; (4) use `check_discord_status` for "is Discord down?" questions, combined with the docs when needed; (5) use `search_discord_images` when the user wants to see a screenshot or asks where something is in the UI; (6) search queries must stand on their own ("that tutorial" → "Linked Roles tutorial"); (7) no tool for greetings; (8) keep values and placeholders exactly as the docs show them.

**Model fallbacks:** the free Gemini tier often returns `503 high demand`. The LLM is `gemini-3.5-flash-lite` with `.with_fallbacks()` to three other Gemini models, each with `bind_tools()`, so a busy model doesn't break a conversation.

## 7. Agent traces

Every required sample question, with the tools the agent chose **on its own**, their arguments, and the final answer. Full tool results are in [`traces.json`](traces.json). (Wording varies slightly between runs.)

| Needs | Question | Tools used | |
|---|---|---|---|
| Docs only | CSP blocks fetch to my backend | `search_discord_docs` ×2 | ✅ |
| Docs only | Gateway Close Event code for Invalid Shard | `search_discord_docs` → `NO_RELEVANT_RESULTS` | ✅ |
| Time only | What's today's date? | `get_time` | ✅ |
| Both tools | Turn 1: What are Linked Roles? | `search_discord_docs` | ✅ |
| Both tools | Turn 2: `.env` variables with a date header | `get_time` + `search_discord_docs` | ✅ |
| No tool | Hi, what can you help me with? | none | ✅ |

#### Docs only: My embedded web app inside Discord gets blocked by the...

> My embedded web app inside Discord gets blocked by the browser's Content Security Policy whenever it tries to fetch data from my external backend API. Why is this happening and how do I fix it?

Thread: `csp`

| # | Tool | Arguments | Result (first line) |
|---|---|---|---|
| 1 | `search_discord_docs` | `{"query": "Content Security Policy CSP fetch external backend API"}` | Source: activities/building-an-activity.mdx (score 0.70) |
| 2 | `search_discord_docs` | `{"query": "Using External Resources CSP URL mappings"}` | Source: activities/development-guides/networking.mdx (score 0.76) |

<details>
<summary><b>Final answer</b></summary>

This happens because Discord Activities run inside a sandboxed environment enforced by a Content Security Policy (CSP). To protect user privacy (hiding IP addresses) and block malicious endpoints, Discord routes your Activity's network requests through the Discord proxy. Any direct fetches to external URLs outside of allowed exceptions (like Discord's own API or CDN) will be blocked with a CSP error.

### How to Fix It

To fix this, you need to configure **URL Mappings** in the Discord Developer Portal and potentially use the Embedded App SDK's `patchUrlMappings` utility if you are using third-party libraries.

#### Step 1: Configure URL Mappings in the Developer Portal
1. Go to the [Discord Developer Portal](https://discord.com/developers/applications).
2. Select your application and navigate to **Activities** -> **URL Mappings** on the left-hand sidebar.
3. Add a new mapping for your backend API:
   - **Prefix:** `/api` (or any path prefix you prefer)
   - **Target:** Your backend domain **without** the protocol (e.g., `your-backend-api.com` instead of `https://your-backend-api.com`).

*Exampleing mapping rule:*
| PREFIX | TARGET |
| :--- | :--- |
| `/api` | `your-backend-api.com` |

Once configured, instead of fetching `https://your-backend-api.com/users`, your app should make requests relative to the proxy, such as `/api/users`. Discord's proxy will forward them securely to your backend.

#### Step 2: Handle Third-Party Libraries (If Applicable)
If the CSP error is being triggered by a third-party npm package that hardcodes an external URL you cannot change directly in your fetch code, you can use the Embedded App SDK's `patchUrlMappings` function to intercept and rewrite those requests in production:

```javascript
import { patchUrlMappings } from '@discord/embedded-app-sdk';

const isProd = process.env.NODE_ENV === 'production';

async function setupApp() {
  if (isProd) {
    patchUrlMappings([{ prefix: '/foo', target: 'foo.com' }]);
  }
  // Start app initialization...
}
```
*(Note: `patchUrlMappings` modifies global `fetch`, `WebSocket`, and `XMLHttpRequest` objects, so use it only when necessary for third-party libraries).*

***

**Sources:**
- `activities/development-guides/local-development.mdx`
- `activities/development-guides/networking.mdx`

</details>

#### Docs only: What is the Gateway Close Event code for Invalid Shard,...

> What is the Gateway Close Event code for Invalid Shard, and can you reconnect?

Thread: `shard`

| # | Tool | Arguments | Result (first line) |
|---|---|---|---|
| 1 | `search_discord_docs` | `{"query": "Gateway Close Event Invalid Shard reconnect"}` | NO_RELEVANT_RESULTS: the indexed docs (Discord Activities guides and Tutorials) do not cover this topic. |

**Final answer:**

> The Activities and Tutorials docs you can search don't cover it.

#### Time only: What's today's date?

> What's today's date?

Thread: `date`

| # | Tool | Arguments | Result (first line) |
|---|---|---|---|
| 1 | `get_time` | `{"timezone": "UTC"}` | Thursday 10 December 2026, 18:12:23 (UTC) |

**Final answer:**

> Today's date is Thursday, December 10, 2026 (UTC).

#### Both tools (turn 1): What are Linked Roles in Discord?

> What are Linked Roles in Discord?

Thread: `linked-roles`

| # | Tool | Arguments | Result (first line) |
|---|---|---|---|
| 1 | `search_discord_docs` | `{"query": "Linked Roles"}` | Source: tutorials/configuring-app-metadata-for-linked-roles.mdx (score 0.83) |

<details>
<summary><b>Final answer</b></summary>

According to the official developer documentation (`tutorials/configuring-app-metadata-for-linked-roles.mdx`):

**Linked Roles** are a type of role in Discord that require users to connect a third-party service and meet specific criteria defined by an app. 

Key aspects of linked roles include:
* **Criteria:** While a role's requirement could simply be connecting to a third-party service, it is often more specific—such as having a verified account, reaching certain stats, or having a minimum number of followers.
* **App Integration:** Apps define their own role connection metadata (via an OAuth2 flow granting the `role_connections.write` scope), allowing server admins to configure these roles within their servers.
* **User Experience:** Users connect their external accounts via Discord's OAuth2 consent screen (accessed through the server's **Linked Roles** menu), and once the criteria are met, Discord automatically grants them the role.

</details>

#### Both tools (turn 2): Give me the .env variables needed for that tutorial,...

> Give me the .env variables needed for that tutorial, with a comment header containing today's date.

Thread: `linked-roles`

| # | Tool | Arguments | Result (first line) |
|---|---|---|---|
| 1 | `get_time` | `{"timezone": "UTC"}` | Thursday 10 December 2026, 18:12:56 (UTC) |
| 2 | `search_discord_docs` | `{"query": "Linked Roles .env variables"}` | Source: tutorials/configuring-app-metadata-for-linked-roles.mdx (score 0.75) |

**Final answer:**

> Based on the tutorial "Configuring App Metadata for Linked Roles", here are the `.env` variables needed for the app, including a comment header with today's date (10 December 2026):
>
> ```env
> # Date: 2026-12-10
> DISCORD_CLIENT_ID=<your OAuth2 client Id>
> DISCORD_CLIENT_SECRET=<your OAuth2 client secret>
> DISCORD_TOKEN=<your bot token>
> DISCORD_REDIRECT_URI=https://<your-project-name>.glitch.me/discord-oauth-callback
> COOKIE_SECRET=<random generated UUID>
> ```
>
> Source: `tutorials/configuring-app-metadata-for-linked-roles.mdx`

#### No tool: Hi, what can you help me with?

> Hi, what can you help me with?

Thread: `hello`

**Tools called:** none

**Final answer:**

> I can help you with building Discord Activities using the Embedded App SDK and following official Discord developer tutorials (such as Linked Roles, user-installable apps, hosting on Cloudflare Workers, and community invites). 
>
> Whenever you have questions about developing for Discord, I'll search the official documentation and give you practical answers with code and configuration examples based strictly on those guides!


---

## Bonus

### Bonus 2: Streamlit app ✅

`streamlit run app.py` opens a chat app (screenshot at the top):

- Imports the agent from `agent.py` once (`@st.cache_resource`), so the graph and the vector DB load a single time.
- Each browser session gets its own `thread_id`, so follow-up questions work; **New conversation** starts a fresh thread.
- Every answer shows **one expandable box per tool call**, with the arguments and the full result (the retrieved docs), so you can see exactly what the answer is based on.
- Example-question buttons, and a friendly message instead of a crash when Gemini is busy.

### Bonus 3: Live public API tool ✅

`check_discord_status()` calls `https://discordstatus.com/api/v2/summary.json` (public, no key) and returns the overall status, only the components that have problems, active incidents with their latest update, and scheduled maintenance. If the site can't be reached it returns a message instead of failing.

| Question | Tools used | Answer |
|---|---|---|
| Is Discord having any problems right now? | `check_discord_status` → *All Systems Operational* | "Discord's systems are currently all operational with no active incidents reported." |
| My Activity suddenly stopped loading. Is Discord having an outage, and if not, what should I check in my URL mappings? | `check_discord_status` + `search_discord_docs("URL mappings")` | No outage; then four checks from the docs: no protocol in the target, targets must be directories, longer prefixes before shorter ones, and a `/` mapping to the app's public URL (`local-development.mdx`, `building-an-activity.mdx`). |

The second question shows the agent combining a live API with RAG the way a developer would debug: rule out an outage first, then check your own setup.

### Bonus 1: Multimodal embeddings ✅

The 18 pages reference **48 images (45 unique)**: developer-portal screenshots, Discord dialogs and flow diagrams. They are added to the vector DB so a question can return the matching picture (notebook section *Bonus 1*).

**Model: `nomic-embed-vision-v1.5`** (Nomic API, same key). It is trained to share a vector space with `nomic-embed-text-v1.5`, so a **text question** (embedded with the text model as `search_query`) can be compared directly with **image vectors**, with no local download (unlike CLIP).

- **Preparing the images:** PNG, JPG, WebP and the first frame of the 2 animated GIFs are loaded as RGB on a white background; **43 images** are embedded as pixels. The 2 SVG diagrams can't be sent as pixels without extra system libraries, so they are caption-only.
- **Captions:** each image is linked to the doc section it appears in (the chunk containing `[Image: alt]`), e.g. *"Local Development > URL Mapping: Configuring your URL Mapping"*.
- **Two Chroma collections** (cosine, in the same `chroma_db/`): `discord_images` (43 pixel vectors) and `discord_image_captions` (45 caption vectors).

**Evaluation.** Three methods: **vision** (question vs image pixels), **caption** (question vs captions), and **hybrid** (both rankings fused with Reciprocal Rank Fusion). Each was tested on 10 questions written in my own words, each with the one image that answers it (rank of the right image; `-` = not in the top 10):

| Question | Vision | Caption | Hybrid |
|---|:-:|:-:|:-:|
| Where do I set up URL mappings in the developer portal? | 3 | 3 | 3 |
| How do I turn on Activities for my app? | 1 | 1 | 1 |
| Where do I add the OAuth2 redirect URI? | 3 | 1 | 1 |
| What does the consent screen look like when connecting an account for a linked role? | 7 | 1 | 5 |
| Show me the invite dialog inside Discord | 1 | 1 | 1 |
| Where do I choose which platforms my Activity supports? | 3 | 1 | 1 |
| What does the prompt look like when an Activity opens an external website? | - | 1 | 4 |
| Where is the ngrok forwarding URL? | - | 1 | 7 |
| Where do I paste the Interactions Endpoint URL? | - | 1 | 5 |
| How do I find my Activity's debug logs on mobile? | 2 | 1 | 1 |
| **Hit@1** | **2/10** | **9/10** | **5/10** |
| **Hit@3** | **6/10** | **10/10** | **6/10** |

**What this shows:**
- **Caption search wins clearly** (9/10 first, 10/10 in the top 3). The one "miss" is the URL-mappings question, where the two images above the settings-page screenshot are the ✅/❌ URL-mapping examples from the same section, which are also correct answers.
- **Vision alone is weak on these images.** Most are dark, text-heavy UI screenshots (settings pages, dialogs); the vision model captures *how an image looks* much better than *what the small text in it says*, so different settings pages look alike. It does work when the picture is visually distinctive (the invite dialog, the Activities toggle).
- **Equal-weight fusion hurts.** RRF gives the weak vision ranking the same vote as the strong caption ranking, so it pulls correct images down (5/10).

**Decision:** the `search_discord_images` tool uses **caption** search by default; vision and hybrid stay available (`method="vision"` / `"hybrid"`) and both collections stay in the vector DB. Vision scores are also on a much lower scale (~0.10) than text-to-text scores (~0.75), another reason not to mix them naively.

**In the agent and the app:** a 4th tool, `search_discord_images(query)`, returns the top 3 images with caption and page. For *"Show me where to configure URL mappings in the Discord developer portal"* the agent called `search_discord_docs` **and** `search_discord_images`, answered with the steps (Activities → URL Mappings → Prefix/Target) and the image path, and the Streamlit app displays the screenshots under the answer:

![Streamlit with images](images/streamlit_images.png)

---

## Design decisions and what I learned

- **Small chunks for search, full sections for the answer.** Section expansion fixed the `.env` question without making every chunk bigger.
- **A relevance cutoff makes "I don't know" possible.** Vector search always returns *something*; without a cutoff, the out-of-scope question got four unrelated chunks.
- **Tool descriptions steer the agent.** In the first run, turn 2 searched for `.env variables application id public key client secret` (no "Linked Roles"), and the top result came from a different page. Adding *"include the tutorial or topic name from the conversation"* to the tool description changed the query to `Linked Roles .env variables`, and all four results came from the right tutorial.
- **Answer only from the docs.** Without RAG the model mixed real facts with invented details (CSP) and answered out-of-scope questions from memory (Invalid Shard). The system prompt and the `NO_RELEVANT_RESULTS` signal keep every Discord answer grounded and citable.
- **Measure, don't assume.** I expected the hybrid image search to win; the evaluation showed caption search is far better on text-heavy UI screenshots, so the tool uses captions.
- **Free tiers need resilience.** Model fallbacks plus a LangGraph `RetryPolicy` turned frequent `503` errors from crashes into short waits.

## Limitations

- Only the Activities guides and Tutorials are indexed (as required), so questions about the Gateway, interactions or other API reference pages are answered with "not covered".
- Free-tier Gemini models can be slow or busy; answers vary a little between runs.
- Memory is in-process (`InMemorySaver`): conversations reset when the app restarts.
- The relevance cutoff (0.65) was tuned on the sample questions; very short or vague queries can fall below it.
- Image search was evaluated on only 10 questions, and the 2 SVG diagrams are searchable by caption only.