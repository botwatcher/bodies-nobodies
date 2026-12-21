import cv2
import tkinter as tk

#SETTINGS
COLOR_RECTANGLE         = (0,165,255)
RECTANGLE_THICKNESS     = 3

COLOR_BOT_LOOKING       = (0,230,70)
COLOR_BOT_WATCHING      = (0, 255, 255)
FONT                    = cv2.FONT_HERSHEY_SIMPLEX
FONT_SIZE               = 0.6
FONT_THICKNESS          = 2
FONT_LINE_TYPE          = cv2.LINE_4

#Find out screen size of the current main screen
#(excludes peripherals)
root = tk.Tk()
root.update_idletasks()
root.attributes('-fullscreen', True)
root.state('iconic')
screen_width = root.winfo_screenwidth()
screen_height = root.winfo_screenheight()
root.destroy()

#The desired output width and height (current screen size from above)
                                        #size_ratio = 100
OUTPUT_SIZE_WIDTH = screen_width        #2560//2 #16 * size_ratio
OUTPUT_SIZE_HEIGHT = screen_height      #1600//2 #10 * size_ratio

#Initialize a face cascade using the frontal face haar cascade provided
faceCascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

#Open the first webcam device
capture = cv2.VideoCapture(0)

while True:
    #Retrieve the latest image from the webcam
    rc, fullSizeBaseImage = capture.read()

    #Low res - resize the image to 320x240
    baseImage = cv2.resize(fullSizeBaseImage, (320, 240))

    #Flip image vertically so image acts as mirror
    flippedImage = cv2.flip(baseImage, 1)

    #Close all windows on "q" key pressed
    pressedKey = cv2.waitKey(2)
    if pressedKey == ord('q'):
        cv2.destroyAllWindows()
        exit(0)

    #Result image is the image we will show the user, which is a
    #combination of the original image from the webcam and the
    #overlayed rectangle for the largest face
    resultImage = flippedImage.copy()

    #For the face detection, we need to make use of a gray colored
    #image so we will convert the baseImage to a gray-based image
    gray = cv2.cvtColor(flippedImage, cv2.COLOR_BGR2GRAY)

    #Now use the haar cascade detector to find all faces in the image
    faces = faceCascade.detectMultiScale(gray, 1.2, 5)

    #Display  text if no faces seen
    if len(faces) == 0:
         cv2.putText(resultImage,
                    'bot is looking...',
                    (30,30),
                    FONT, 
                    FONT_SIZE,
                    COLOR_BOT_LOOKING,
                    FONT_THICKNESS,
                    FONT_LINE_TYPE)
         
    #For now, we are only interested in the 'largest' face, and we
    #determine this based on the largest area of the found
    #rectangle. First initialize the required variables to 0
    maxArea = 0
    x = 0
    y = 0
    w = 0
    h = 0

    #Loop over all faces and check if the area for this face is
    #the largest so far
    for (_x,_y,_w,_h) in faces:
        if  _w*_h > maxArea:
            x = _x
            y = _y
            w = _w
            h = _h
            maxArea = w*h

            #Draw a rectangle
            cv2.rectangle(resultImage,  
                            (x-10, y-20),
                            (x + w+10 , y + h+20),
                            COLOR_RECTANGLE,
                            RECTANGLE_THICKNESS)
            
            #Insert text on video
            cv2.putText(resultImage, 
                        "bot is watching", 
                        (x-30, y-30), 
                        FONT, 
                        FONT_SIZE, 
                        COLOR_BOT_WATCHING, 
                        FONT_THICKNESS, 
                        FONT_LINE_TYPE)
    
    #Resize the image back to fullscreen
    largeResult = cv2.resize(resultImage, (OUTPUT_SIZE_WIDTH,OUTPUT_SIZE_HEIGHT))

    #Finally, we want to show the images in the window
    cv2.imshow("botwatcher", largeResult)
