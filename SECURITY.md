# Security

## Report a vulnerability

Report it privately: open the repository's **Security** tab and choose **Report a vulnerability**. Please do not open a public issue for it.

Include the commit or version, the steps to reproduce it, and what an attacker gains. A report without steps to reproduce is closed.

Fixes go into the latest version only.

## What `swik serve` exposes

- It listens on `127.0.0.1`, so only this computer can reach it. `--host 0.0.0.0` opens it to your whole network.
- It has no API key. Anyone who can reach the port can use the model.
- It refuses browser requests from other websites. Pages on this computer, desktop apps and browser extensions can use it.
