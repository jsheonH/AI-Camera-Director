# Verification

Verified on 2026-11-03 with Python 3.9 and the versions in `requirements-lock.txt`.

- Result: **17 passed, 1 skipped** in 19.84 seconds.
- The skipped case is the real file-uploader UI driver because Streamlit 1.50's `AppTest` does not expose `file_uploader`; image bytes, EXIF correction, invalid uploads, and size validation are covered directly.
- The full AppTest path passed: choices for both tasks, Part B fitting, Part A candidate generation, personalized results, blind evaluation, and user isolation.
- Part A adapter/session import and Part B feature/model round-trip have dedicated integration tests.

These checks validate software integration, not preference-model accuracy or photographic quality.
