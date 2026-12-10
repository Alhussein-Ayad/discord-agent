# Agent traces

## Docs only: My embedded web app inside Discord gets blocked by the browser's Content Security Policy whenever it tries to fetch data from my external backend API. Why is this happening and how do I fix it?

Thread: `csp`

| # | Tool | Arguments |
|---|---|---|
| 1 | `search_discord_docs` | `{"query": "Content Security Policy CSP fetch external backend API"}` |
| 2 | `search_discord_docs` | `{"query": "Using External Resources CSP URL mappings"}` |

**Final answer:**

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

---

## Docs only: What is the Gateway Close Event code for Invalid Shard, and can you reconnect?

Thread: `shard`

| # | Tool | Arguments |
|---|---|---|
| 1 | `search_discord_docs` | `{"query": "Gateway Close Event Invalid Shard reconnect"}` |

**Final answer:**

The Activities and Tutorials docs you can search don't cover it.

---

## Time only: What's today's date?

Thread: `date`

| # | Tool | Arguments |
|---|---|---|
| 1 | `get_time` | `{"timezone": "UTC"}` |

**Final answer:**

Today's date is Thursday, December 10, 2026 (UTC).

---

## Both tools (turn 1): What are Linked Roles in Discord?

Thread: `linked-roles`

| # | Tool | Arguments |
|---|---|---|
| 1 | `search_discord_docs` | `{"query": "Linked Roles"}` |

**Final answer:**

According to the official developer documentation (`tutorials/configuring-app-metadata-for-linked-roles.mdx`):

**Linked Roles** are a type of role in Discord that require users to connect a third-party service and meet specific criteria defined by an app. 

Key aspects of linked roles include:
* **Criteria:** While a role's requirement could simply be connecting to a third-party service, it is often more specific—such as having a verified account, reaching certain stats, or having a minimum number of followers.
* **App Integration:** Apps define their own role connection metadata (via an OAuth2 flow granting the `role_connections.write` scope), allowing server admins to configure these roles within their servers.
* **User Experience:** Users connect their external accounts via Discord's OAuth2 consent screen (accessed through the server's **Linked Roles** menu), and once the criteria are met, Discord automatically grants them the role.

---

## Both tools (turn 2): Give me the .env variables needed for that tutorial, with a comment header containing today's date.

Thread: `linked-roles`

| # | Tool | Arguments |
|---|---|---|
| 1 | `get_time` | `{"timezone": "UTC"}` |
| 2 | `search_discord_docs` | `{"query": "Linked Roles .env variables"}` |

**Final answer:**

Based on the tutorial "Configuring App Metadata for Linked Roles", here are the `.env` variables needed for the app, including a comment header with today's date (10 December 2026):

```env
# Date: 2026-12-10
DISCORD_CLIENT_ID=<your OAuth2 client Id>
DISCORD_CLIENT_SECRET=<your OAuth2 client secret>
DISCORD_TOKEN=<your bot token>
DISCORD_REDIRECT_URI=https://<your-project-name>.glitch.me/discord-oauth-callback
COOKIE_SECRET=<random generated UUID>
```

Source: `tutorials/configuring-app-metadata-for-linked-roles.mdx`

---

## No tool: Hi, what can you help me with?

Thread: `hello`

**Tools called:** none

**Final answer:**

I can help you with building Discord Activities using the Embedded App SDK and following official Discord developer tutorials (such as Linked Roles, user-installable apps, hosting on Cloudflare Workers, and community invites). 

Whenever you have questions about developing for Discord, I'll search the official documentation and give you practical answers with code and configuration examples based strictly on those guides!

---

## Bonus: live status: Is Discord having any problems right now?

Thread: `status`

| # | Tool | Arguments |
|---|---|---|
| 1 | `check_discord_status` | `{}` |

**Final answer:**

Discord's systems are currently all operational with no active incidents reported.

---

## Bonus: status + docs: My Activity suddenly stopped loading inside Discord. Is Discord having an outage right now, and if not, what should I check in my URL mappings?

Thread: `status-docs`

| # | Tool | Arguments |
|---|---|---|
| 1 | `check_discord_status` | `{}` |
| 2 | `search_discord_docs` | `{"query": "URL mappings"}` |

**Final answer:**

According to Discord's status page, all systems are currently operational with no active incidents or outages.

If your Activity has suddenly stopped loading, you should review your URL mappings in your application's settings under **Activities -> URL Mappings**. Based on the official documentation (`activities/development-guides/local-development.mdx` and `activities/building-an-activity.mdx`), check the following rules:

1. **Protocol Omission in Targets:** Ensure your URL targets do **not** include a protocol (like `https://` or `http://`). For example, omit `https://` and use just `your-url.com` or your tunnel URL (e.g., `funky-jogging-bunny.trycloudflare.com`).
2. **Directory Targets Only:** Targets must point to a directory. Setting a target to a specific file (e.g., `example.com/index.html`) is unsupported and can cause unexpected behavior.
3. **Prefix Ordering (Globbing):** If you have multiple prefix URLs that share an initial path, the **shortest** prefix path must be placed **last**. For example, if you have both `/foo` and `/foo/bar`, place `/foo/bar` before `/foo` so that requests are matched correctly.
4. **Base Application Mapping:** For your main application serving endpoint, ensure you have a mapping pointing to your public URL (such as your local tunnel) with the prefix set to `/`.

---
