import cv2 as cv

# Cascade files
cascade_path = "haarcascade_frontalface_default.xml"
cascade_path_2 = "haarcascade_eye.xml"
cascade_path_3 = "haarcascade_smile.xml"

# Load Haar Cascades once
face_cas = cv.CascadeClassifier(cascade_path)
eyes_cas = cv.CascadeClassifier(cascade_path_2)
smile_cas = cv.CascadeClassifier(cascade_path_3)

# Check that cascades loaded correctly
if face_cas.empty():
    print("Error: Could not load face cascade")
    exit()

if eyes_cas.empty():
    print("Error: Could not load eye cascade")
    exit()

if smile_cas.empty():
    print("Error: Could not load smile cascade")
    exit()

# Open camera
cam = cv.VideoCapture(0)

cam.set(cv.CAP_PROP_FRAME_WIDTH, 640)
cam.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
cam.set(cv.CAP_PROP_FPS, 30)

if not cam.isOpened():
    print("Error: Could not open camera")
    exit()

while True:

    ignore, img = cam.read()

    if not ignore:
        print("Error: Could not read frame")
        break

    # Convert frame to grayscale
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cas.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    # Process each detected face
    for (x, y, w, h) in faces:

        # Face ROI
        gray_face = gray[y:y + h, x:x + w]
        color_face = img[y:y + h, x:x + w]

        # Draw face rectangle
        cv.rectangle(
            img,
            (x, y),
            (x + w, y + h),
            (255, 255, 0),
            2
        )

        # Detect eyes inside face
        eyes = eyes_cas.detectMultiScale(
            gray_face,
            scaleFactor=1.1,
            minNeighbors=5
        )

        # Detect smiles inside face
        smiles = smile_cas.detectMultiScale(
            gray_face,
            scaleFactor=1.7,
            minNeighbors=20
        )

        # Draw eyes
        for (ex, ey, ew, eh) in eyes:

            cv.rectangle(
                color_face,
                (ex, ey),
                (ex + ew, ey + eh),
                (0, 0, 255),
                2
            )

        # Draw smiles
        for (sx, sy, sw, sh) in smiles:

            cv.rectangle(
                color_face,
                (sx, sy),
                (sx + sw, sy + sh),
                (0, 255, 0),
                2
            )

    # Show frame
    cv.imshow("Face, Eye & Smile Detection", img)
    cv.moveWindow("Face, Eye & Smile Detection", 0, 0)

    # Press Q to quit
    if cv.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
cam.release()
cv.destroyAllWindows()