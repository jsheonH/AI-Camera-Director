# Free Streamlit Community Cloud deployment

Create an app at https://share.streamlit.io using the GitHub account with access
to jsheonH/AI-Camera-Director. Select:

- Repository: jsheonH/AI-Camera-Director
- Branch: Joseph-mobile-webcam
- Main file: cloud_app.py
- Python: 3.11

The root requirements.txt installs the app dependencies. cloud_app.py enables
random session profiles and the full Live Director workflow automatically.
Open the resulting HTTPS URL
directly in Safari/Chrome and allow camera access, or use the photo uploader.

cloud_pairs contains only the original, unmodified rendered images referenced
by pilot p01. Pair metadata remains in data/. No runtime databases or personal
photos should be committed. Local runs continue to use data/render when present.

This demo stores photos, choices and models on the server temporarily. A new
session starts a new profile; restarts/redeployment may lose data. Download
results before leaving. No permanent accounts or retention guarantee is provided.
Before wider distribution, add automated retention and usage quotas.

Acceptance: in two separate browsers, complete six choices per channel, save
taste, take/upload a photo, generate results and download. Verify the second
browser cannot select the first session's profile. Test on a real iPhone before
presenting. Deployment and device checks are not implied by syntax checks.

## Live Director network setup

The default uses Google STUN. Community Cloud and restrictive mobile networks
may require TURN; restoring the UI alone does not establish media connectivity.
In Manage app → Settings → Secrets, provide your relay's RTC JSON as a TOML string:

```toml
DIRECTOR_RTC_CONFIG = '{"iceServers":[{"urls":["stun:stun.l.google.com:19302"]},{"urls":["turns:YOUR_RELAY:443?transport=tcp"],"username":"YOUR_TEMPORARY_USER","credential":"YOUR_TEMPORARY_PASSWORD"}]}'
```

Replace placeholders with issued TURN credentials. Never commit credentials.
RTC credentials are delivered to the browser; use limited-lifetime credentials
and rotate before expiry. No relay subscription is created by this code.
Test START, personalized guidance after saving framing preferences, front/rear
camera, STOP, current-frame capture and result generation on Wi-Fi and cellular.
