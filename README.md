Audio-to-[A,V,S] Mapper is an interactive social robotics application that interprets how a person speaks rather than only what they say. It analyzes vocal characteristics—pitch, pitch variation, loudness, and pitch contour—and classifies the speaker’s intent as approval, prohibition, attention, comfort, or neutral communication.

Each intent is mapped to a three-dimensional affective tag:

Arousal: calm to excited
Valence: unpleasant to pleasant
Stance: withdraw to approach

The project includes a microphone-powered demo that transcribes speech locally using Whisper and measures tone from the recorded audio. Recognition is confidence-weighted, allowing unclear input to produce weaker robotic responses. The same system can operate through adjustable sliders, preset tones, visual affect charts, and a simulated robot face.

Built with Python, NumPy, Matplotlib, sounddevice, and faster-whisper, the project also provides automated tests, generated results and figures, and a PowerPoint presentation explaining the concept and implementation.
<img width="1430" height="836" alt="live_praise" src="https://github.com/user-attachments/assets/f93ebc9a-2e31-4814-96b6-b5bf320ea37c" />
<img width="1600" height="736" alt="avs_space" src="https://github.com/user-attachments/assets/5c2b6969-cf67-41c9-80f8-4784c4008b38" />
<img width="1920" height="448" alt="voices" src="https://github.com/user-attachments/assets/f16b8978-96c0-4955-b7c6-821ca9573a0c" />
