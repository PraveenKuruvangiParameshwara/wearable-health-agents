# Safety Features: Fall Detection, Crash Detection, SOS, Check In

Fall Detection uses the accelerometer and gyroscope to detect a hard
fall; if the wearer is immobile afterward, Apple Watch can automatically
call emergency services and notify emergency contacts. Crash Detection
does the same for severe vehicle crashes. Check In lets a user notify a
trusted contact automatically if they haven't reached a destination by
an expected time — a missed Check In should be treated as elevated
priority, especially for users with a fall or cardiac history. Emergency
SOS (and, on Ultra 4, satellite SOS when off-grid) lets the user
manually trigger emergency contact. These are safety-net features: any
analytics layer should treat repeated or unresolved safety events as the
highest-priority signal in the entire platform, ahead of routine fitness
or sleep coaching.
