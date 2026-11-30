# Private testing and original AIRC-SMARTCLASS replay

The opt-in testing configuration is for a trusted local or authenticated private tunnel only. Never publish it via an anonymous tunnel. The normal Compose configuration does not enable the extra test accounts.

From the repository on the desktop:

```powershell
git pull origin main
docker compose -f compose.yaml -f compose.testing.yaml --profile vision up -d --no-deps --build api web
Invoke-RestMethod http://localhost:9096/api/health
Invoke-RestMethod http://localhost:9096/api/testing/config
```

Existing MongoDB and vision services must already be running. This replaces only the API and frontend; it does not rebuild vision. Browser: http://localhost:9095. Existing private admin/reviewer credentials remain valid. The login screen shows separate test accounts with one-click role-specific login only when testing mode is enabled.

For remote testing, stop any previous tunnel and host the two new ports on the desktop:

```powershell
devtunnel host -p 9095 -p 9096
```

On the laptop, connect with the same authenticated account using the actual tunnel ID, then open http://localhost:9095. Keep both tunnel terminals open. Do not enable anonymous access. Stop this testing configuration when finished; return to the normal Compose configuration to disable the known test credentials.

## Original dataset, no generated demo data

Open Sessions → Original dataset replay. Select your existing `PresenceIQ_V11_3_Full_Video_Tracking_Results.zip` from the original V11.3 AIRC-SMARTCLASS video 001 run. The raw 9.31 GB dataset ZIP is not the tracking-results archive. The browser checks the completed-run metadata, core frame IDs, counts, confidence values and expected coverage before posting any observations. It uses only the saved original tracking records. It creates a separate historical classroom session, sends batches of 100, records progress in the browser, and closes the session after import. An interrupted import can resume using the same archive in the same browser. Select the imported session to see temporal evidence and export CSV.

The import does not rerun the model, upload raw imagery, establish ground truth, or create named identities. Live webcam inference remains available in separate live sessions. The historical archive must match the supported V11.3 CSV/JSON schema; if not, the importer displays a validation error and does not invent data. Previously recorded manual test sessions are not deleted.

The original archive is not committed to GitHub and must be supplied by its owner. Tests use tiny in-memory fixtures solely to check parsing logic; no fixture is inserted into the application database.
