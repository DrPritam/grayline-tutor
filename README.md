# GrayLine Tutor

Add a file and GrayLine-Qwen3-14B teaches it to you, part by part, through the Featherless API.
Without a file it is a normal chat.

Runs on Streamlit Community Cloud from `tutor.py`. It needs two secrets, set in the app's settings and never in this repository:

- `FEATHERLESS_API_KEY`
- `APP_PASSWORD`

The app refuses to run online with a stored key and no password.
