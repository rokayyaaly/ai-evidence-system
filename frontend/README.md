# Frontend

React app for Veritrace, the evidence authentication system. See the
[main README](../README.md) for setup, configuration and deployment.

```bash
npm install
npm start      # dev server on :3000; /api is proxied to http://127.0.0.1:8000
npm test
npm run build
```

- `src/App.js`: upload screen
- `src/Report.jsx`: report (verdict, findings, custody, visuals)
- `src/api.js`: API calls; set `REACT_APP_API_URL` if the API is on another domain
