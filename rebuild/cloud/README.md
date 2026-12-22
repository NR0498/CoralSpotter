# CoralSpotter cloud: sign-in and hosted contributions

The public site runs the model in the visitor's browser. Signed-in users can **contribute** analysed photos, rate them and correct masks. Users with the **reviewer** role can accept or reject any contribution, and only accepted items reach training.

| Piece | Service | Where |
|---|---|---|
| Sign-in, roles | **Clerk** | ClerkJS in the page; session tokens verified in the API |
| Records | **Supabase Postgres** | table `contributions` (Row Level Security on, no public policies) |
| Photos, masks | **Supabase Storage** | private bucket `contributions`, served via 10-minute signed URLs |
| API | **Vercel Python function** | `/api/*` → `api/index.py` (FastAPI, `rebuild/cloud/app.py`) |

## One-time setup

### 1. Supabase

1. Create a project, either at supabase.com or through Vercel with `vercel integration add supabase`.
2. Open the **SQL editor** and run [`schema.sql`](schema.sql). It creates the table, the stats and quota functions, and the private bucket.
3. From *Project Settings → API*, note the **Project URL** and the **service_role** key. The service_role key is server-only: never put it in the page.

### 2. Clerk

1. Create an application, either at clerk.com or with `vercel integration add clerk`, and choose the sign-in methods you want.
2. *API keys*: note the **publishable key** (`pk_…`), the **JWT public key (PEM)**, and the **ClerkJS script URL** from the "script tag" snippet. Copy the URL exactly; it changes between Clerk SDK versions.
3. *Sessions → Customize session token*: add the claim
   ```json
   { "role": "{{user.public_metadata.role}}" }
   ```
   This lets the API read roles without calling Clerk. Without it, set `CLERK_SECRET_KEY` and roles are looked up and cached.
4. *Domains / allowed origins*: add your production domain, and `http://localhost:8780` for local checks.
5. **Make a reviewer:** *Users → (user) → Metadata → Public* → `{ "role": "reviewer" }`. Everyone else is a contributor. A role change applies at the user's next token refresh (about a minute) or after they sign in again.

### 3. Build the site with cloud features

```powershell
.venv-model/Scripts/python rebuild/build_web.py --cloud `
  --clerk-publishable-key pk_live_xxx `
  --clerk-script-url "https://<your-clerk-frontend-api>/npm/@clerk/clerk-js@<ver>/dist/clerk.browser.js"
```

This writes `rebuild/web-dist/` with the dashboard, the model, `api/index.py` plus `api/_lib/`, `requirements.txt`, and a `vercel.json` that routes `/api/*` to the function. No secrets are written into the build.

### 4. Vercel project and environment variables

```powershell
cd rebuild/web-dist
vercel link
vercel env add SUPABASE_URL production
vercel env add SUPABASE_SERVICE_ROLE_KEY production      # mark as sensitive
vercel env add CLERK_JWT_KEY production                  # paste the PEM; \n escapes also work
vercel env add CLERK_AUTHORIZED_PARTIES production       # e.g. https://coralspotter.vercel.app
# optional
vercel env add CLERK_SECRET_KEY production               # only if you skip the session-token claim
vercel env add MAX_CONTRIBUTIONS_PER_DAY production      # default 30 per user
vercel deploy --prod
```

`CLERK_AUTHORIZED_PARTIES` must list every origin the site is served from (production domain, custom domains). Tokens issued for any other origin are rejected. Preview deployments get their own URLs, so add those too if you want sign-in to work on previews.

### 5. Check it

1. `https://<domain>/api/health` should return `{"status":"ok"}`.
2. Sign in, analyse a photo with "Add this photo…" ticked, and confirm the Dataset tab shows it.
3. Sign in as a reviewer: Accept and Reject appear only for reviewers.

## Getting contributions into training

```powershell
cd rebuild
$env:SUPABASE_URL="https://<project>.supabase.co"; $env:SUPABASE_SERVICE_ROLE_KEY="..."
../.venv-model/Scripts/python -m cloud.export_accepted --output data/contributed-cloud
../.venv-model/Scripts/python train.py --shuffle global --epochs 20 --lr-schedule poly --warmup-steps 500 --class-weights inv-sqrt --seed 42 --extra-train data/contributed-cloud
```

Only accepted items are exported. Exact or near duplicates of any Coralscapes image are dropped. Human corrections replace model predictions, and categories marked wrong become "unlabelled".

## Security model

- The browser never holds a Supabase key. Every read and write goes through the API with a verified Clerk token.
- Token checks: RS256 signature against your PEM key, `exp`/`nbf` with 10 s leeway, a **required** `azp` from your allow-list, and `sub` as the user ID.
- **Contributors** can upload, and can rate or correct their *own* items. **Reviewers** can do that for any item, and can also accept or reject.
- Uploads: at most 4 MB per request (Vercel's limit is about 4.5 MB). The browser downscales photos to ≤ 2048 px. The server re-encodes them, which drops EXIF/GPS, validates label maps (IDs 1–39, matching sizes), and enforces a per-user daily quota.
- Photo IDs are 32-hex UUIDs; anything else returns 404. Storage errors return 502 without upstream details.
- Not covered yet: abuse moderation beyond review, IP-level rate limiting (Vercel Firewall rules can add this), and an audit log beyond `reviewed_by`/`reviewed_at`.

## Tests

`rebuild/test_cloud.py` covers the API and store against an in-memory fake of Supabase's REST and Storage endpoints, with real RS256 tokens. `test_build_web.py` packages the cloud build and imports its `api/index.py` in a fresh process. The full browser flow (sign in → analyse → contribute → feedback → reviewer accepts; a contributor sees no review buttons) was also checked in headless Edge against the same fake, with ClerkJS replaced by a stand-in. Real Clerk and Supabase accounts have **not** been exercised: do step 5 after the first deploy.
