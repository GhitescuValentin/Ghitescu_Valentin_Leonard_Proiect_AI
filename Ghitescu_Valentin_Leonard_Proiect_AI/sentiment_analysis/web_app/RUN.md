Quick run instructions for the web app

Double-click method (Windows):
- Double-click `run_web.bat` in `sentiment_analysis/web_app/` → a console will open and Streamlit will start.
- To stop, switch to the console window and press Ctrl+C, or double-click `stop_web.ps1`.
- If you prefer the older "open new window" behavior with a dedicated start/stop pair that remembers the PID, use:
  - `run_web_windowed.bat` to start (opens a new window and writes a `.streamlit_pid` file)
  - `stop_web_windowed.bat` to stop (reads PID file and stops the process; falls back to `stop_web.ps1` if file missing)

