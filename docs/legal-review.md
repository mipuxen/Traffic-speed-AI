# Legal review checklist (South Korea)

This is a checklist and a set of research notes, not legal advice and not a certification. Completing it
does not make a deployment lawful. Laws change: re-check every citation at [law.go.kr](https://www.law.go.kr/)
before relying on it.

## Status

| Item | Decision | Date | Notes |
| --- | --- | --- | --- |
| Use so far | Synthetic data only | 2026-12-08 | No public-road capture has been made |

## Research notes (checked 2026-12-08)

Versions read on law.go.kr:

- Personal Information Protection Act (개인정보 보호법), Act No. 21445, amended 2026-03-10, in force 2026-09-11.
- Enforcement Decree (개인정보 보호법 시행령), Presidential Decree No. 36804, in force 2026-11-10.
- Road Act (도로법) Article 61, Act No. 21480, in force 2026-09-18.
- Road Traffic Act (도로교통법) Article 68, Act No. 21728, in force 2026-12-03.

The article texts below were checked against those versions. The interpretations in the right-hand column
are research notes from an AI-assisted review, not a ruling: no published PIPC interpretation was found for
this exact use (roadside speed statistics from a camera on a tripod).

| Provision | What it says | What it may mean here |
| --- | --- | --- |
| PIPA Art. 25(1) | Nobody may install and operate a fixed video device (고정형 영상정보처리기기) in a public place except in listed cases. Item 5: collecting, analysing and providing traffic information by someone with legitimate authority (정당한 권한). Item 6: cases where captured video is not stored, as set by decree. | A camera aimed continuously at one road segment is a strong candidate for Art. 25. A hobby purpose does not exempt it. Item 5 needs legitimate authority, which a private project does not have. |
| Decree Art. 22(1) | Item 1: temporarily processing captured video to compute statistics such as visitor counts, gender or age band. Item 2: similar cases after PIPC deliberation and resolution. | Item 1 is the closest fit for an in-memory, aggregate-only design. Whether speed statistics count is not settled; item 2 would need a PIPC decision. |
| PIPA Art. 25(4), Decree Art. 24 | Operators must post a sign people can easily see, stating purpose and location, filming area and hours, and a contact person. Website notice replaces the sign only in specified cases. | A no-storage statistics setup still needs a visible sign. |
| PIPA Art. 25(5) | Operators must not use the camera for another purpose, point it elsewhere, or use audio recording (녹음기능은 사용할 수 없다). | No audio, ever. Saving clips, screenshots or plate crops would also defeat the no-storage basis. |
| PIPA Art. 25(2), 25-2(2) | No filming into bathrooms, toilets, saunas, changing rooms and similar places. | Applies to anyone, hobbyists included. Check the field of view. |
| PIPA Art. 25-2 | A person operating a mobile video device (이동형) for work purposes may film identifiable people in public places only on listed grounds (an Art. 15(1) ground, or clear notice with no objection), and must make the filming recognisable by light, sound, sign and similar means (Decree Art. 27-2). | If a short, attended session with a portable camera counts as mobile and is purely personal, the work-purpose rule may not apply. "Portfolio" does not settle the purpose. |
| PIPA Art. 58(2), Art. 58-2 | Art. 58(2) disapplies Art. 15 and some other articles to fixed-camera processing authorised by Art. 25(1). Art. 58-2: the Act does not apply to information that can no longer identify anyone, reasonably considering time, cost and technology. | Aggregate statistics may fall under Art. 58-2. The identifiable frames processed before aggregation do not. |
| Road Act Art. 61(1) | Occupying a road or road area with structures, objects or other facilities needs permission from the road authority. | A tripod on the road or road area may need permission. Permission for the tripod is not authority to collect traffic information. |
| Road Traffic Act Art. 68(2) | Nobody may carelessly leave objects on a road that could obstruct traffic. | Keep equipment off the carriageway and attended. |

PIPC guidance cited by the review, not re-checked page by page here:
[fixed-camera guide (Dec 2024)](https://www.privacy.go.kr/front/bbs/bbsView.do?bbsNo=BBSMSTR_000000000049&bbscttNo=20779),
[mobile-camera guide (Sep 2024)](https://pipc.go.kr/np/cop/bbs/selectBoardArticle.do?bbsId=BS289&mCode=D040070020&nttId=10833).

### Private property

Filming from a private parcel changes the road-occupation question but not the camera question: PIPC
treats places open to unrestricted access or passage as public, and deliberately filming a public road from
private land is not an obvious exemption. No ruling on that exact combination was found.

## What the code does about it

| Requirement | Current behaviour |
| --- | --- |
| No storage of video | Frames stay in memory by default. The opt-in `--overlay` review video is the only frame output: every frame is masked first (faces, plate band of every detected vehicle, outside the detection region when cropping), the run stops and deletes the file if masking fails, and it is written locally only. Masking is best effort, so treat the file as possibly identifiable and delete it after review. |
| No audio | Only the video stream is opened (PyAV video stream, OpenCV video capture). |
| Aggregate output | The dashboard database holds hourly counts and speed sums only; CLI output (JSON, or `--csv`) is per-vehicle rows without images, plates or location. Treat that per-vehicle output as potentially personal if it is kept. |
| Identifiable processing | Unavoidable: detection runs on unmasked frames in memory. Masking only applies to the optional review video. |
| Notice | Not handled by code. A test session needs a visible sign (see below). |

## Before any public-road capture

1. Read the current Act, Decree and PIPC guidance (links above) and decide which rule applies to the actual
   setup: fixed (Art. 25) or mobile (Art. 25-2), personal or work purpose.
2. Check that the purpose fits a permitted ground. Local-only processing, masking or a hobby purpose do not
   by themselves make collection lawful.
3. Put up a sign readable by the people filmed: purpose, location, filming area and hours, and a contact.
   A small sign passing drivers cannot read is unlikely to be enough.
4. Keep the tripod off the road and road area unless the road authority has given permission. Never leave
   equipment unattended.
5. Never record audio, never film into private premises or the sensitive places in Art. 25(2), never film covertly.
6. Check the terms of every dataset, model and camera service used.
7. Record each decision in the Status table with date and reasoning.
8. If anything is unclear, stop and ask the PIPC or a lawyer.

## Until then

Use synthetic data, licensed datasets, or a closed test site where everyone recorded has consented.

## Dependencies and licences

Wheels are installed by the user from PyPI; this repository does not redistribute them or any model weights.
Anyone who packages the application with its dependencies must review the bundled native libraries.

| Package | Use | Licence | Notes |
| --- | --- | --- | --- |
| YOLOX-s weights (Megvii) | vehicle detection | Apache-2.0 (repository) | Published as a release asset of the Apache-2.0 YOLOX repository; no separate weight licence found. Downloaded by `scripts/download_weights.py` with a pinned SHA-256, not redistributed. |
| YuNet weights (OpenCV Zoo) | face detection for masking | MIT | Downloaded with a pinned SHA-256, not redistributed. |
| onnxruntime | model inference on CPU | MIT | |
| trackers (Roboflow) | ByteTrack multi-object tracking | Apache-2.0 | |
| supervision | detection container for trackers | MIT | |
| PyAV | decoding and presentation timestamps | BSD-3-Clause | Binary wheels bundle FFmpeg (reports LGPL-3.0-or-later) and other codec libraries, including GPL-licensed libx264 and libx265 in the Linux 19.0.2 wheel. |
| opencv-python | live capture, resizing, YuNet | Apache-2.0 | Wheels bundle FFmpeg (LGPL) and Qt 5 (LGPL-3.0); `opencv-python-headless` avoids Qt. |
| numpy | arrays | BSD-3-Clause | |
| fastapi, uvicorn | local dashboard | MIT, BSD-3-Clause | |
| certifi (via httpx, requests) | CA bundle | MPL-2.0 | File-level copyleft; unmodified use needs no action. |
