Jarvice Lite v{version} - offline voice assistant for Windows 10/11 (64-bit)
=========================================================================

QUICK START
  1. Unzip the whole "Jarvice" folder anywhere you like (for example D:\Jarvice or your Desktop).
     Keep Jarvice.exe next to the "_internal" and "models" folders.
  2. Double-click Jarvice.exe. The first start opens a short setup in the console window:
     what to call you, a 3-second microphone test, a speaker test, wake acknowledgement style
     (speech or chime) and optional Spotify. Press Ctrl+C at any time to quit without saving.
  3. Say "Hey Jarvis" (or press Ctrl+Alt+J), wait for the reply, then speak, e.g.
       "what time is it"      "set a timer for 5 minutes"     "open notepad"
       "play Believer"        "turn on dark mode"             "what's the battery"
  4. Close the console window (or press Ctrl+C in it) to quit Jarvice.

EVERYDAY USE: TRAY ICON, NO CONSOLE (JarviceTray.exe)
  - JarviceTray.exe runs Jarvice in the background: no console window, just an icon in the system tray
    (click the ^ arrow next to the clock if you don't see it). Jarvice.exe stays the console version for
    setup and troubleshooting. Output of the tray version goes to logs\console.log in your data folder.
  - Icon colours: green = idle, blue = listening/speaking, grey = paused, amber = game mode, red = error.
  - Left-click the icon to wake Jarvice (same as Ctrl+Alt+J). Right-click for the menu: Pause/Resume listening,
    Game mode: Auto, Start with Windows, Show overlay, Open settings file, Open logs folder, Run setup, Quit.
  - Only one Jarvice runs at a time; starting it again just shows "Jarvice is already running".

START WITH WINDOWS (off by default)
  - Tray menu > Start with Windows, or:  Jarvice.exe --autostart on | off | status
  - This adds a per-user "Jarvice" entry under HKCU\...\CurrentVersion\Run (no admin needed). If you move the
    folder, the tray menu offers to update the entry. The installer's uninstaller removes it.

GAME MODE AND PAUSING
  - When a fullscreen game (or an exe listed under hibernate.games) is in front, Jarvice steps aside within
    about 4 seconds: the wake word and microphone are released, speech models are unloaded, the overlay hides.
    Ctrl+Alt+J still works for a single command. Everything returns when you leave the game.
  - Say "pause listening" (or use the tray menu) to switch the wake word off; press Ctrl+Alt+J and say
    "resume listening" (or use the tray) to turn it back on. Reminders and alarms still ring while paused.
  - Turn automatic game mode off with the tray toggle or  hibernate: enabled: false  in user_config.yaml.

HOTKEY AND WAKE WORD
  - Wake word: "Hey Jarvis". Works offline; the model ships in the "models" folder.
  - Hotkey: Ctrl+Alt+J always works, even when the microphone wake word is unavailable.

PERSONAL LEARNING (stays on this PC, in learning.db in your data folder)
  - Facts: "remember that my sister's birthday is 12 March", "when is my sister's birthday",
    "what do you know about me", "forget that". Passwords, codes and account numbers are never stored.
  - Routines: "when I say study mode, turn on dark mode and open notepad", then "yes". Later just say
    "study mode". "what routines do I have", "delete routine study mode". Shutdown, closing/installing apps
    and Wi-Fi changes are never allowed in a routine.
  - Corrections: if it mishears, say "no, I said <word>". It fixes the command and remembers the word.
  - Suggestions: after a few days it may offer a daily spoken nudge or a shortcut for things you do often.
    Say yes or no. "stop nudges" turns nudges off. It never runs anything on its own.
  - Jarvice.exe --reset-user-data also deletes everything it learned.

USEFUL COMMANDS (run from a Command Prompt or PowerShell in the Jarvice folder)
  Jarvice.exe --setup             re-run the setup (title, microphone, speakers, wake style, Spotify)
  Jarvice.exe --check-models      offline self-test of the speech, wake and voice-detection models
  Jarvice.exe --show-data-dir     show where your settings and data are stored
  Jarvice.exe --reset-user-data   delete your personal settings/data (asks you to type YES first)
  Jarvice.exe --text              type commands instead of speaking
  Jarvice.exe --offline-tts       use the built-in Windows voice instead of the online voice
  Jarvice.exe --no-setup          start without ever opening the setup automatically
  Jarvice.exe --autostart status  show whether Jarvice starts with Windows (on / off to change it)
  Jarvice.exe --no-tray           run without the tray icon

MUSIC
  Works without any account keys: songs open in the Spotify app (if installed) or on YouTube.
  Optional: paste your own Spotify Client ID during --setup, then run  Jarvice.exe --spotify-login  once.

WINDOWS SMARTSCREEN / ANTIVIRUS
  Jarvice.exe is not code-signed yet, so Microsoft Defender SmartScreen may show "Windows protected your PC".
  Click "More info" > "Run anyway". If your antivirus quarantines a file in "_internal",
  restore it and allow the Jarvice folder. Only run copies you got from a source you trust.

MICROPHONE
  If Jarvice cannot hear you: Windows Settings > Privacy & security > Microphone > allow
  "Let desktop apps access your microphone". Re-run  Jarvice.exe --setup  to test and pick a mic.

PRIVACY
  Speech recognition, the wake word and voice detection run entirely on this PC; no audio is uploaded.
  Your settings and data stay local:
    - portable copy (writable folder):  <Jarvice folder>\user_data
    - installed / read-only copy:       %LOCALAPPDATA%\Jarvice
  The internet is used only for the natural online voice (edge-tts; falls back to the offline Windows
  voice), web searches/weather you ask for, Spotify/YouTube when you play music, and (only when Gemini is
  enabled via your own API key) sending an unmatched phrase plus up to 4 recent turns to Google Gemini.

UNINSTALL
  Portable: delete the Jarvice folder (run  Jarvice.exe --reset-user-data  first to wipe your data,
  or also delete %LOCALAPPDATA%\Jarvice if it exists).
  Installed: Settings > Apps > Installed apps > Jarvice Lite > Uninstall.
