# Finch frontend

React, TypeScript and Vite client for the Finch FastAPI research service. Run it alongside your existing backend. The archive contains no credentials, datasets, trained models or server code.

## Local setup

Use Node.js 22.12+ and npm. Back up any existing frontend directory before extracting this one beside backend. From the Finch project root in PowerShell, run

```powershell
Set-Location frontend
npm ci
Copy-Item .env.example .env.local
notepad .env.local
```

Set VITE_SUPABASE_URL to your Supabase project URL and VITE_SUPABASE_ANON_KEY to its public anon or publishable key. All VITE_ variables are visible to browsers. Keep service-role keys, OAuth secrets, database credentials and Groq tokens on the server.

Enable Google sign-in in Supabase Authentication. Configure Google's OAuth client with the callback URL shown by Supabase and allow http://localhost:5173/ in the Supabase redirect list. The app requires a real Google session. Optional VITE_PRIVACY_URL and VITE_TERMS_URL link to existing policy pages.

VITE_API_BASE_URL defaults to http://127.0.0.1:8000. Use only a trusted Finch backend because requests include the session bearer token. Start FastAPI separately and allow the frontend origin, GET, POST and Authorization and Content-Type headers in its CORS settings.

```powershell
npm run dev
```

Open http://localhost:5173/ and sign in. Restart Vite after changing environment variables. Ctrl+K or Cmd+K opens search. Submit a binary classification problem to start one autonomous run. Selecting a saved task opens its history without starting another run.

## Integration

The API adapter is in src/api.ts. It expects GET /health, GET and POST /research-tasks, and the following routes under /research-tasks/{id}.

- GET the task itself and GET /activity for the ordered event feed.
- POST /auto-run for discovery, analysis, training, evaluation and reporting.
- GET /results and GET /chat with optional result_id for saved runs.
- POST /chat with question and result_id for follow-ups. Questions and relevant research context may be sent to Groq.
- GET /exports/{filename}?result_id=... for research_pipeline.py, best_model.joblib and research_report.pdf.

The backend generates each export. Older runs may lack exports or saved results. Evaluation charts use returned metrics. Server-side figure paths are local to the backend, so use the PDF for embedded figures. Only load trusted joblib files.

## Deployment

Run npm run check for type checking and npm run build for a production build. Serve dist over HTTPS with navigation fallback to index.html. Add the deployed origin to CORS and the Supabase redirect list, and rebuild when changing environment variables.

Before making Finch public, verify that FastAPI validates each Supabase bearer token and enforces per-user ownership for tasks, activity, chat, results and exports. The frontend sign-in screen alone cannot isolate users on a shared API.
