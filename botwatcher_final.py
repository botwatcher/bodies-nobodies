# thank you to the OpenCV haar cascade tutorial from version 3 and older by Ana Huamán for most of this code
from __future__ import print_function
import cv2 as cv

# add path to haar - thanks behnamazimi from https://github.com/opencv/opencv/issues/22644
face_cascade = cv.CascadeClassifier(cv.data.haarcascades + 'haarcascade_frontalface_default.xml')

def detectAndDisplay(frame):
    # haar cascades are a good ol fashioned black and white algorithm so we first change the colours
    frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    frame_gray = cv.equalizeHist(frame_gray)

    # Detect faces (outputs a list of rectangles)
    faces = face_cascade.detectMultiScale(frame_gray, 1.1, 5, 5, (100,100)) # set an arbitrary minimum size and increased min neighbours parameter to stop it clocking tiny background stuff as faces
    if len(faces) == 0:
        cv.putText(frame,"I forgot that diva's name", (40, 40), cv.FONT_HERSHEY_SIMPLEX, 1, (90, 190, 0), 2)

    # draw graphics around each rectangle in the list
    for (x,y,w,h) in faces:
        color = (200, 100, 100)
        thickness = 2
        r = 10
        d = 5
        x2 = x + w
        y2 = y + h

        # Top left
        cv.line(frame, (x + r, y), (x + r + d, y), color, thickness)
        cv.line(frame, (x, y + r), (x, y + r + d), color, thickness)
        cv.ellipse(frame, (x + r, y + r), (r, r), 180, 0, 90, color, thickness)

        # Top right
        cv.line(frame, (x2 - r, y), (x2 - r - d, y), color, thickness)
        cv.line(frame, (x2, y + r), (x2, y + r + d), color, thickness)
        cv.ellipse(frame, (x2 - r, y + r), (r, r), 270, 0, 90, color, thickness)

        # Bottom left
        cv.line(frame, (x + r, y2), (x + r + d, y2), color, thickness)
        cv.line(frame, (x, y2 - r), (x, y2 - r - d), color, thickness)
        cv.ellipse(frame, (x + r, y2 - r), (r, r), 90, 0, 90, color, thickness)

        # Bottom right
        cv.line(frame, (x2 - r, y2), (x2 - r - d, y2), color, thickness)
        cv.line(frame, (x2, y2 - r), (x2, y2 - r - d), color, thickness)
        cv.ellipse(frame, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness)
        
        # diva (my code obvs)
        cv.putText(frame, "Who is that diva?", (40, 40), cv.FONT_HERSHEY_SCRIPT_COMPLEX, 1, (255, 0, 0), 2)
    # mirror image
    frame = cv.flip(frame, 1)
    # display in window
    cv.imshow("diva detector", frame)


while True:
    # read camera stream
    cap = cv.VideoCapture(0)
    ret, frame = cap.read()

    if not cap.isOpened:
        print('--(!)Error opening video capture')
        exit(0)

    if frame is None:
        print('--(!) No captured frame -- Break!')
        break
    
    detectAndDisplay(frame)
    if cv.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv.destroyAllWindows()

    
