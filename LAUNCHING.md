# Launching ECM Tracker on Windows

Double-click **Start ECM Tracker.bat** in the application folder. It finds the
application relative to its own location, so no paths need editing. A command
window appears briefly and closes once the application has started.

On every start the launcher:

1. finds `uv`, and installs it with the
   [official uv installer](https://docs.astral.sh/uv/getting-started/installation/)
   if it is missing (winget is tried if that installer is blocked);
2. runs `uv sync`, which creates or updates this folder's own `.venv` (a few
   milliseconds when nothing changed), and marks `.venv` as ignored by Dropbox;
3. starts ECM Tracker without a console window.

If something fails, the window stays open and shows the error. If `uv sync`
fails while an older environment exists (for example offline), you can still
start the application with that environment.

## Desktop shortcut with the application icon

1. Right-click **Start ECM Tracker.bat** and choose **Show more options > Send to >
   Desktop (create shortcut)** (or **Send to > Desktop** on Windows 10).
2. Right-click the new desktop shortcut and open **Properties > Change Icon**.
3. Browse to **assets\app_icon.ico** inside the application folder, select the
   icon, and apply the changes. If Windows says the batch file contains no icons,
   dismiss that message and browse to the icon file.
4. Rename the shortcut to **ECM Tracker**.

The custom icon belongs to the shortcut. Keep the batch file in the application
folder; create a shortcut on each computer after placing the folder where you
want it. Recreate the shortcut if you move the application folder later.

## First-time setup on another computer

Double-click **Start ECM Tracker.bat**; the first start needs an internet
connection and takes a minute (uv, Python 3.12 and the packages are downloaded).
No terminal is needed.

Optionally double-click **1_install_uv.bat** first: it does steps 1 and 2 above
without starting the application and keeps the window open, so you can read
the result.

Share the source application folder without your `.venv`; each computer needs
its own environment, which the launcher creates.

## Running Python scripts and macros

Inside the application, use **Scripting → Console** or **Scripting → Editor** (see
`SCRIPTING.md`). To run a saved script or recorded macro without opening a window,
open a terminal in the application folder and run:

    uv run tracker --run path\to\macro.py

`uv run tracker --script path\to\macro.py` opens the application and runs the script
in it.
