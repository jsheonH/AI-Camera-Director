# Free Streamlit Community Cloud deployment

Create an app at https://share.streamlit.io using the GitHub account with access
to jsheonH/AI-Camera-Director. Select:

- Repository: jsheonH/AI-Camera-Director
- Branch: Joseph-mobile-webcam
- Main file: cloud_app.py
- Python: 3.11

The root requirements.txt installs the app dependencies. cloud_app.py enables
random session profiles and still-photo mode automatically; no secrets are needed.
Live WebRTC is not offered in this deployment. Open the resulting HTTPS URL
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
