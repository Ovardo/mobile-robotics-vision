import cv2
import numpy as np


##########################
#### CONFIG VARIABLES ####
##########################

REAL_WIDHT = 124 # [cm] Width of map in real world 
REAL_HEIGHT = 89 # [cm] Height of map in real world 

PIXEL_WIDTH = 1920 # Widht of map in pixel = 70 cm (important to set widht/height ratio equal to real ratio)
PIXEL_HEIGHT = 1367 # Height of map in pixel = 50 cm

THYMIO_DIAMETER = 14 # [cm] used for obstacle clearance/expansion
MIN_OBSTACLE_DIST = 2 # [cm] minimun distance we allow between obstacles and thymio 

DOWNSCALE_FACTOR = 40 # Constant use to downscale original image to cellgrid used for A-star 


########################################################################
######################## MAIN FUNCTIONS ################################
########################################################################

def homography(frame, detector):
    """
    Looks for auroco marker in 'frame'
    If all 4 corners are detected return: 'homography_matrix' and 'destination_corners' 
    If not all 4 corners are detected return: none, none
    Somewhat isnpried by: https://learnopencv.com/automatic-document-scanner-using-opencv/
    """
    # initialize
    source_corners = np.zeros((4,2))
    courners_found = 0

    # detcing of aruco markers
    corners, ids, _ = detector.detectMarkers(frame)

    # verify *at least* one ArUco marker was detected
    if len(corners) > 0:
        # loop over the detected ArUCo corners
        for (markerCorner, markerID) in zip(corners, ids.flatten()):
            # extract the marker corners (which are always returned in top-left, top-right, bottom-right, and bottom-left order)
            markerCorner = markerCorner.reshape((4, 2))
            (topLeft, topRight, bottomRight, bottomLeft) = markerCorner
            # get corner of map based marker ID
            outside_corners = [topLeft, topRight, bottomRight, bottomLeft]
            if markerID in [0,1,2,3]:
                source_corners[markerID] = outside_corners[markerID]
                courners_found += 1

    if courners_found == 4:
        destination_corners = [[0, 0], [PIXEL_WIDTH, 0], [PIXEL_WIDTH, PIXEL_HEIGHT], [0, PIXEL_HEIGHT]]
        homography_matrix = cv2.getPerspectiveTransform(np.float32(source_corners), np.float32(destination_corners))
    else:
        homography_matrix = None
        destination_corners = None
        
    return homography_matrix, destination_corners


def warpPerspective(frame, homography_matrix, destination_corners):
    """Wrapper function for openCVs warpPerspectie"""
    warped_frame = cv2.warpPerspective(frame, homography_matrix, (destination_corners[2][0], destination_corners[2][1]), flags=cv2.INTER_LINEAR)
    return warped_frame


def colour_masking(frame, verbose=False):
    """Returns map of environemnt based on color-tresholding"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    green_mask = cv2.inRange(hsv, np.array([35 , 70 , 20]), np.array([70 , 255, 255]))
    blue_mask  = cv2.inRange(hsv, np.array([80 , 100, 20]), np.array([140, 255, 255])) # blue_mask for testing
    red_mask   = cv2.inRange(hsv, np.array([0  , 100, 20]), np.array([10 , 255, 255])) \
               + cv2.inRange(hsv, np.array([160, 100, 20]), np.array([179, 255, 255]))

    if verbose:
        masks = np.hstack((red_mask, green_mask, blue_mask))
        cv2.imshow("Red, Green, Blue masks", masks)

    return red_mask, green_mask
        

def expand_obstacles(obstacle_mask, expansion_size_cm=THYMIO_DIAMETER+2*MIN_OBSTACLE_DIST, expansion_type=cv2.MORPH_ELLIPSE):
    """Expands obstacles and removes outliers using OpenCV morphological operations."""
    expansion_size_pixel = int(expansion_size_cm * PIXEL_WIDTH/REAL_WIDHT)

    def _remove_outliers(mask):
        """Removes outliers by using OpenCV morphological operator "Opening"."""
        kernel_size = (40, 40) 
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
        opening_mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        return opening_mask

    def _dilate_obstacles(mask):
        """Dilates the obstacle mask."""
        kernel_size = (expansion_size_pixel, expansion_size_pixel) 
        kernel = cv2.getStructuringElement(expansion_type, kernel_size)
        dilated_obstacles = cv2.dilate(mask, kernel, iterations=1) 
        return dilated_obstacles
    
    filtered_obstacle_mask = _remove_outliers(obstacle_mask)
    expanded_obstalce_mask = _dilate_obstacles(filtered_obstacle_mask)

    return expanded_obstalce_mask


def find_goal_center(goal_mask):
    """Finds centroid of goal_mask"""
    contours, _ = cv2.findContours(goal_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # If there are no contours, return None (no goal found)
    if not contours:
        return None
    # Assuming only one contour (the largest) is the goal
    largest_contour = max(contours, key=cv2.contourArea)
    # Calculate the moments of the contour to find the centroid
    M = cv2.moments(largest_contour)
    if M["m00"] != 0:
        center_x = int(M["m10"] / M["m00"])
        center_y = int(M["m01"] / M["m00"])
        return (center_x, center_y)
    else:
        return None
    

def downscale_mask(mask, downscale_factor=DOWNSCALE_FACTOR):
    """Downscale mask by a factor of downscale_factor"""
    scale_factor = 1/downscale_factor
    resized_mask = cv2.resize(mask, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_AREA)
    _, resized_mask_binary = cv2.threshold(resized_mask, 1, 255, cv2.THRESH_BINARY)
    return resized_mask_binary


def create_map(frame, verbose=False):
    """Combines all the map creation functions into steamlined process"""
    # get masks for colours defined in colour_masking()
    red_mask, green_mask = colour_masking(frame)
    # get goal pixel and cell center
    goal_center_pixel = find_goal_center(green_mask)
    goal_center_cell = pixel_to_cell(goal_center_pixel)
    # expand obstacles and down scale for more efficient A-star
    expanded_red_mask = expand_obstacles(red_mask,expansion_type=cv2.MORPH_ELLIPSE)
    downscaled_expanded_red_mask = downscale_mask(expanded_red_mask)
    # normalize and turn into numpy array to 
    normalized_expanded_red_mask = downscaled_expanded_red_mask/255
    downscaled_expanded_red_mask_array = np.array(normalized_expanded_red_mask, dtype=np.uint8)

    if verbose:
        cv2.drawMarker(green_mask, goal_center_pixel, color=(0,250,0), markerType=cv2.MARKER_SQUARE, thickness=25)
        visualize_masks = np.concatenate((red_mask, green_mask, expanded_red_mask), axis=1)
        cv2.imshow("Red - Green - Expanded red", visualize_masks)

    return downscaled_expanded_red_mask_array, goal_center_cell


def detect_thymio(frame, detector, verbose=False):
    """
    Detects thymio with aruco marker and return its x,y position (both in pixel and cell) and angle.

    Remark:
        Arucomarker detection/visualization is strongly inspired by Adrian Rosebrock: 
        https://pyimagesearch.com/2020/12/21/detecting-aruco-markers-with-opencv-and-python/
    """

    frameCopy = frame.copy()
    cX = None
    cY = None
    theta = None

    (corners, ids, rejected) = detector.detectMarkers(frame)
    
    if len(corners) > 0:
        for (markerCorner, markerID) in zip(corners, ids.flatten()):
            if markerID == 4:
                # Unpack the marker corners
                (topLeft, topRight, bottomRight, bottomLeft) = markerCorner[0].astype(int)
                # Compute and draw the center (x, y)-coordinates of the ArUco marker
                cX = int((topLeft[0] + bottomRight[0]) / 2.0)
                cY = int((topLeft[1] + bottomRight[1]) / 2.0)
                # Compute angle of Thymio-robot
                topFront = (int((topLeft[0]+topRight[0]) / 2) ,int((topLeft[1]+topRight[1]) / 2))
                center = (cX,cY)
                # Vector starting from center of thymio pointing in forward thymio direction 
                forwardVector = np.array(topFront) - np.array(center)
                theta = np.arctan2(forwardVector[1], forwardVector[0])

                if verbose:
                    # Draw the bounding box of the ArUCo detection
                    cv2.line(frameCopy, topLeft, topRight, (0, 255, 0), 2)
                    cv2.line(frameCopy, topRight, bottomRight, (0, 255, 0), 2)
                    cv2.line(frameCopy, bottomRight, bottomLeft, (0, 255, 0), 2)
                    cv2.line(frameCopy, bottomLeft, topLeft, (0, 255, 0), 2)
                    # Draw the center of ArUco marker (x, y)-coordinates
                    cv2.circle(frameCopy, center, 4, (0, 0, 255), -1)
                    pos_info_str = f"POSITION: pixel: {center}, cm: {pixel_to_cm(center)}, cell: {pixel_to_cell(center)}"
                    cv2.putText(frameCopy, pos_info_str,(20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    # Draw the ArUco marker ID on the frame
                    cv2.putText(frameCopy, str(markerID), (topLeft[0], topLeft[1] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    # Draw angle vector
                    cv2.line(frameCopy, center, topFront, (0, 255, 0), 2)
                    ang_info_str = f'ANGLE: rad: {round(theta,2)}, deg: {theta*180//np.pi}'
                    cv2.putText(frameCopy, ang_info_str, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    if verbose:
       cv2.imshow("Thymio marker detector", frameCopy)

    if cX is None: # No thymio detected  
        return None, None, None, None, None
   
    xy_cell = pixel_to_cell((cX,cY))
    return  cX, cY, theta, xy_cell[0], xy_cell[1]


########################################################################
########################### HELPER FUNCTIONS ###########################
########################################################################

def pixel_to_cell(pixel):
    cell_x = pixel[0] // DOWNSCALE_FACTOR
    cell_y = pixel[1] // DOWNSCALE_FACTOR
    return (cell_x, cell_y)

def pixel_to_cm(pixel):
    cm_x = round(pixel[0]*(REAL_WIDHT/PIXEL_WIDTH),1)
    cm_y = round(pixel[1]*(REAL_HEIGHT/PIXEL_HEIGHT),1)
    return (cm_x, cm_y)

def cm_to_pixel(x_cm, y_cm):
    x_pixel = round(x_cm*(PIXEL_WIDTH/REAL_WIDHT),1)
    y_pixel = round(y_cm*(PIXEL_HEIGHT/REAL_HEIGHT),1)
    return x_pixel, y_pixel

def get_center_pixel_of_cell(cellX,cellY):
    pixelX = cellX*DOWNSCALE_FACTOR - DOWNSCALE_FACTOR/2 
    pixelY = cellY*DOWNSCALE_FACTOR - DOWNSCALE_FACTOR/2
    return pixelX, pixelY


############################################################################
######################## FUNCTION FOR VISUALIZATION ########################
############################################################################

def visualize_kalmanfiltering(frame, xhat_cm, yhat_cm, theta_hat, way_points):
    """
    This function is used to visualize deviation in the kalmanfilter. When camera is covered one can see how
    the estimated position (circle) and angle (arrow) slowly deviates from the real world pose. It also plots the
    calculated A-star path.
    """
    frame_copy = frame.copy()

    xhat, yhat = cm_to_pixel(xhat_cm, yhat_cm)

    # A-star path
    for i in range(len(way_points)):
        x_point, y_point = cm_to_pixel(way_points[i][0], way_points[i][1])
        cv2.circle(frame_copy, (int(x_point), int(y_point)), radius=5, color=(255, 0, 0), thickness=-1)

        # Draw line between consecutive waypoints
        if i > 0:
            x_prev, y_prev = cm_to_pixel(way_points[i - 1][0], way_points[i - 1][1])
            cv2.line(frame_copy, (int(x_prev), int(y_prev)), (int(x_point), int(y_point)), color=(255, 0, 0), thickness=2)
    
    # Circle - position
    cv2.circle(frame_copy, (int(xhat), int(yhat)), radius=10, color=(0, 255, 0), thickness=-1 )

    # Arrow - angle
    arrow_length = 100
    x_arrow_end = int(xhat + arrow_length * np.cos(theta_hat))
    y_arrow_end = int(yhat + arrow_length * np.sin(theta_hat))
    cv2.arrowedLine(frame_copy, (int(xhat), int(yhat)), (x_arrow_end, y_arrow_end),color=(0, 0, 255), thickness=4, tipLength=0.5)
    
    cv2.imshow("Kalmanfiltered pose visualization", frame_copy)
    
    return frame_copy
    

def create_thymio_detection_frame(frame, detector):
    """
    Does the same as the detect_thymio() function only that this only returns a frame with Thymio pose
    """
    frameCopy = frame.copy()
    (corners, ids, _) = detector.detectMarkers(frame)
    
    if len(corners) > 0:
        for (markerCorner, markerID) in zip(corners, ids.flatten()):
            if markerID == 4:
                # Unpack the marker corners
                (topLeft, topRight, bottomRight, bottomLeft) = markerCorner[0].astype(int)
                # Compute and draw the center (x, y)-coordinates of the ArUco marker
                center = ((topLeft[0] + bottomRight[0]) // 2, (topLeft[1] + bottomRight[1]) // 2)
                # Compute angle of Thymio-robot
                topFront = ((topLeft[0] + topRight[0]) // 2, (topLeft[1] + topRight[1]) // 2)
                forwardVector = np.array(topFront) - np.array(center)
                theta = np.arctan2(forwardVector[1], forwardVector[0])
                # Draw the bounding box of the ArUCo detection
                cv2.polylines(frameCopy, [markerCorner[0].astype(int)], isClosed=True, color=(0, 255, 0), thickness=4)
                # Draw the center of ArUco marker (x, y)-coordinates
                cv2.circle(frameCopy, center, 4, (0, 0, 255), -1)
                pos_info_str = f"POSITION: pixel: {center}, cm: {pixel_to_cm(center)}, cell: {pixel_to_cell(center)}"
                cv2.putText(frameCopy, pos_info_str, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 6)
                # Draw the ArUco marker ID on the frame
                cv2.putText(frameCopy, str(markerID), (topLeft[0], topLeft[1] - 15), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 4)
                # Draw angle vector
                cv2.line(frameCopy, center, topFront, (0, 255, 0), 5)
                ang_info_str = f'ANGLE: rad: {round(theta, 2)}, deg: {theta * 180 // np.pi}'
                cv2.putText(frameCopy, ang_info_str, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 6)
    
    return  frameCopy


if __name__ == "__main__":
   print("Running vision.py")
   