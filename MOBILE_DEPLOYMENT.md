# Mobile web demo

Build from the repository root:

```sh
docker build -t camera-director .
docker run --rm -p 8501:8501 -v director-data:/data camera-director
```

Use a Docker hosting service with HTTPS, WebSocket support, at least 2 GB RAM,
and a persistent volume mounted at `/data`. Route HTTPS to container port 8501.
Run a single replica: this demo uses SQLite and local model files.
Never expose the local named-profile mode: keep `DIRECTOR_HOSTED=1`.

Hosted sessions receive random private profile IDs. Reconnecting in a new
session starts a fresh profile; this is not an account system. Export choices
before closing. Photos and models are stored on the server volume. Before a
public launch, add authentication, quotas, retention and deletion controls.
This configuration is intended for a supervised class demo.

Real A/B photos require rebuilding `data/render` before building the image;
follow the repository README. Otherwise the app displays synthetic practice
pairs. Never include personal runtime databases or secrets in the image.

For remote Live Director, set `DIRECTOR_RTC_CONFIG` through your host's secret
settings to a JSON RTC configuration containing your STUN/TURN servers, e.g.:

```json
{"iceServers":[{"urls":["turn:YOUR_HOST:3478"],"username":"TEMPORARY_USER","credential":"TEMPORARY_PASSWORD"}]}
```

Use short-lived TURN credentials: RTC configuration is sent to the browser.
Cloud hosts must support WebRTC connectivity; TURN may be required across
mobile networks. Do not assume localhost success proves remote video works.

## Phone acceptance checks

- Open the HTTPS URL in iPhone Safari and Android Chrome.
- Choose six pairs per channel, save taste, take/upload a photo and generate results.
- Download the edited image and profile export.
- Open a second browser and verify that it receives a different empty profile.
- Test camera permissions, rear camera, rotation, stop/restart, Wi-Fi and cellular.
- Test Live Director capture and fallback to still camera when video cannot connect.

No hosted URL has been provisioned by these files. Deployment needs a chosen
hosting account and persistent storage; real-device and remote-video QA remain required.
