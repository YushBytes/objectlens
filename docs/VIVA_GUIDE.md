# ObjectLens: Viva and Demonstration Guide

A plain-language guide for presenting and defending ObjectLens.

## 1. The project in one minute

ObjectLens is a web app that finds objects in a webcam feed or an uploaded photo. It draws a box around each object with its name and a confidence score, and it reports how many objects of each kind it found and how fast it ran.

You can choose between three models:
- **YOLO26n**, for the 80 everyday COCO objects. It's fast, so it suits live video.
- **YOLOE**, which knows 4,585 object names but is slower.
- **A hand-gesture model** (rock, paper, peace-sign, face) that runs on Roboflow's cloud servers.

The models are pretrained or trained by others. **I built the application around them; I did not train them.**

I have also **prepared my own gesture model**. I audited the dataset, re-split it so that near-duplicate photos can't leak between train and test, and wrote a tested Colab notebook that fine-tunes YOLO26n and evaluates it. The full GPU training run is still pending, so I have **no trained model or accuracy numbers** to show yet.

## 2. Key ideas, simply

**Object detection vs classification.**
- Classification answers "what is this image?" with one label.
- Detection answers "what objects are where?", with a box, a label and a score for each object. There can be many.

**Bounding box.** A rectangle `(x1, y1, x2, y2)` in pixels: the top-left and bottom-right corners. The server works in original-image pixels. The browser scales the boxes to the size the image is displayed at, so they stay aligned when the window changes.

**Confidence score.** A number from 0 to 1: how sure the model is about that box and label. The threshold slider hides anything below the chosen value (default 0.40). Raising it means fewer but surer detections; lowering it means more detections and more mistakes. The average confidence is **not accuracy**.

**IoU (Intersection over Union).** The overlap area of two boxes divided by the area they cover together. 0 means no overlap and 1 means the boxes are identical.

**NMS (Non-Maximum Suppression).** The model predicts many overlapping boxes for the same object. NMS keeps the highest-scoring one and deletes others of the same class that overlap it by more than an IoU threshold (0.5 here). In ObjectLens, Ultralytics applies it on the server, and I wrote it myself in JavaScript for the browser demo.

**Why YOLO.** It looks at the whole image once with a single network, so it is fast enough for real time on an ordinary CPU. It is also widely used, well documented and comes with pretrained models.

**Why the models have different speeds.**
- Bigger networks and more classes mean more computation.
- YOLO26n has about 2.4 M parameters and takes ~42 ms per frame here.
- YOLOE-11s is larger and scores thousands of classes, at ~200 ms per frame.
- The gesture model runs fast on Roboflow (~60 ms), but the internet round trip adds 1.4–1.8 s.

**Roboflow.** A platform for computer-vision datasets and models. Here it hosts the third-party gesture model. My server sends it the image with my private API key and gets boxes back. The key never reaches the browser.

**Local vs hosted inference.**
- Local: the model runs on my laptop. It's private, needs no internet and costs nothing per image.
- Hosted: the image goes to a cloud server. That needs internet and an API key, uses credits and is slower overall.
- So ObjectLens shows a notice whenever frames are being sent, and it rate-limits hosted requests.

## 3. How things work in the app

**Webcam frames**
1. The browser takes the current camera frame and shrinks it to at most 640 px wide.
2. It sends the frame as a JPEG to `/api/frame`.
3. It waits for the answer before sending the next frame, so only one is ever in flight and nothing piles up.
4. If you switch models or stop the camera, late answers from the old setting are thrown away.

**Class filtering.** "All classes" sends no filter. "Only selected" sends a list of class names, and the server removes every other detection before counting. An empty list therefore means "show nothing", which is different from "show everything". The class list comes from the model itself.

**FPS.** I count how many frames the server actually finished in the last 3 seconds. This is real throughput. It is *not* `1 / inference time`, which would ignore network, encoding and waiting.

**Inference latency.** Timed with a high-resolution clock around just the model call. Separately, the app shows:
- *server processing* (all the server's work);
- *request round trip* (measured in the browser);
- *network & overhead* (round trip minus server time).

**The gesture model's limits.**
- It was trained by someone else on their own photos.
- On four test photos it was right once (rock). It called paper "rock" and missed both peace signs.
- A live webcam test couldn't be completed because another app was using the camera.
- So I report it as a working integration with **unverified quality**.

**What I implemented myself:**
- the Flask API and the detection engine wrapper;
- the shared result format;
- class filtering, summaries and annotation;
- the FPS meter and timing;
- every error message;
- the whole user interface: design, logo, overlay drawing, camera loop, stale-result protection;
- the hosted-request safeguards;
- the EXIF orientation fix;
- the browser demo's preprocessing, output decoding and NMS;
- the tests and the CI/CD workflows.

## 4. Likely viva questions

1. **What does ObjectLens do?** It detects objects in webcam video and images with three models, and shows boxes, labels, confidence, counts and real timings.
2. **Classification vs detection?** Classification gives one label per image. Detection gives a box, a label and a confidence for every object.
3. **Why YOLO?** It is a single-pass network, fast enough for real time on a CPU, with good pretrained models.
4. **What is a confidence threshold?** The minimum score for a detection to be shown. Higher means fewer, surer boxes.
5. **Is the mean confidence the model's accuracy?** No. Accuracy needs labelled ground truth; confidence is only the model's own score.
6. **What is IoU?** The overlap area divided by the combined area of two boxes.
7. **What is NMS and why is it needed?** It removes duplicate overlapping boxes of the same class, keeping the highest-scoring one. Without it, one object would get several boxes.
8. **What IoU threshold does NMS use here?** 0.5, which is what Ultralytics 8.4 uses for this model; I matched it in the browser demo.
9. **Did you train the models?** Not the ones in the app. YOLO26n and YOLOE are Ultralytics pretrained models, and the gesture model was trained by a Roboflow user (CC BY 4.0). My own fine-tuned gesture model is prepared, but its GPU training run is still pending.
10. **What is open-vocabulary detection?** Detecting categories beyond a fixed training list. YOLOE aligns image features with text, and its prompt-free version has 4,585 classes.
11. **Why is YOLOE slower?** It is a bigger model and scores thousands of classes per box.
12. **How does the webcam loop avoid lag?** One request in flight at a time; the next frame is captured only after the answer arrives.
13. **How do you prevent wrong results after switching models?** A generation counter: answers from before the switch are discarded and the in-flight request is cancelled.
14. **How is FPS measured?** Frames actually finished in a sliding 3-second window.
15. **How is the API key protected?** It lives only in `.env` on the server, is sent to Roboflow in a header, and never appears in the HTML, JavaScript or responses. It is absent from Git history too, and I checked that.
16. **Why not put the gesture model in the online demo?** The demo is a static site. Calling Roboflow from it would publish the private key.
17. **How does the online demo work without a server?** The YOLO26n model is exported to ONNX and run in the browser with ONNX Runtime Web (WebAssembly). My JavaScript does the letterboxing, output decoding and NMS.
18. **How do you know the browser demo is correct?** On the test photo it found the same 4 objects as the server, with confidences within 0.01. In Python, the same pipeline matched PyTorch exactly.
19. **What was the EXIF problem?** Phone photos often store pixels sideways with a "rotate me" tag. If the server and the browser disagreed about rotation, boxes would be misplaced. OpenCV and the browser both apply the tag, and the overlay uses the server's dimensions; tests cover orientations 1, 2, 3, 6 and 8.
20. **What performance did you get?** On a Ryzen 5 5600H CPU, YOLO26n ran at ~42 ms per frame and ~20 FPS through the API, and 14.4 FPS in the live UI. YOLOE ran at ~4 FPS, the browser demo at ~4 FPS, and the hosted model at 1.4–1.8 s per request.
21. **What optimisation did you make?** I ran all PyTorch predictions on one long-lived thread, which cut median inference from 56–72 ms to 42 ms.
22. **What are the main limitations?** The custom model is not trained yet, and there is no mAP evaluation of the integrated models. The hosted gesture model is weak and unverified live, the browser camera test used a simulated camera, and the demo is limited to YOLO26n.
23. **Future work?** Run the prepared notebook on a GPU, evaluate the model on the held-out test set and integrate it. Also: measure mAP on a labelled set, and add WebGPU and object tracking.
24. **What was wrong with the original dataset splits?** Validation had only *paper* and test had only *rock*, and near-duplicate photos appeared in more than one split. Test scores would have been meaningless and inflated.
25. **How did you fix it?** I grouped images that come from the same source photo, are near-duplicates (dHash), or were taken in the same phone session. Then I assigned whole groups to train, val and test with a fixed seed. No group crosses splits, and every class is in val and test.
26. **Why fine-tune instead of training from scratch?** With about 840 training images, a COCO-pretrained backbone already knows edges, textures and shapes. Fine-tuning needs far less data and time.
27. **Why isn't the custom model finished?** Training needs a GPU. On 23 December 2026, Colab's free tier refused one because of usage limits, and I did not substitute a smoke-test model or fake numbers. The notebook is reproducible and resumes from checkpoints.
28. **How will you evaluate it?** Validation picks the confidence threshold, and the test set is used once: precision, recall, F1, mAP50, mAP50-95, per-class results and a confusion matrix.

## 5. Demonstration (2–3 minutes)

Preparation:
- Run `python app.py` and open http://127.0.0.1:8765.
- Close Teams, the Camera app and any other app that might hold the webcam.
- Keep `samples/street_cc0.jpg` ready.

| Time | Action | What to say |
|---|---|---|
| 0:00 | Show the interface | "ObjectLens: live camera or image detection, with three models." |
| 0:15 | **Image analysis** → choose `street_cc0.jpg` → **Detect objects** | "YOLO26n finds two people, a bicycle and a car. Each has a box, a label and a confidence. On the right are counts per class and real timings." |
| 0:45 | Move the threshold to 0.80, then **Reset to default** | "Raising the threshold hides less confident detections." |
| 1:00 | **Only selected** → search "person" → tick it | "Class filtering: now only people are counted and drawn." |
| 1:15 | **Download** | "The annotated image at its original resolution, drawn from exactly this result." |
| 1:25 | Choose **Open vocabulary** → **Detect** | "YOLOE knows 4,585 classes and finds handbag, necklace and SUV, but it's slower. Look at the inference time." |
| 1:45 | **Live camera** → **Common objects** → **Start camera** | "Live detection. FPS counts frames actually processed." |
| 2:10 | *(optional, uses credits)* **Hand gestures** → **Start hosted detection** → show rock, paper, peace-sign | "This model runs on Roboflow. Frames are sent at most every 1.5 s, and the notice shows it's external." |
| 2:30 | **Pause** → **Stop**, then show https://yushbytes.github.io/objectlens/ | "The same app with YOLO26n running entirely in the browser, deployed free on GitHub Pages." |

If the gesture model misses a gesture, say so plainly: it is a third-party model with known limitations, and the app is reporting what the model actually returned.

## 6. Manual gesture test (owner)

1. Close any other app that uses the camera.
2. Light your hand from the front and use a plain background. Hold your hand 30–60 cm from the camera, palm facing it.
3. In ObjectLens, choose **Hand gestures** → **Start camera** → **Start hosted detection**.
4. Hold each gesture for about 10 s: **rock** (fist), **paper** (flat open hand), **peace-sign** (index and middle finger).
5. Note which labels appear and their confidence, then **Pause** and **Stop**. Ten seconds per gesture is about 7 Roboflow requests.
