import numpy as np

def angle(a, b, c):
    """Calculate angle between three points"""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    ba = a - b
    bc = c - b
    
    # Calculate cosine of angle
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    cosine = np.clip(cosine, -1.0, 1.0)
    
    # Convert to degrees
    return np.degrees(np.arccos(cosine))

def analyze_posture(kps):
    """
    Analyze posture from keypoints
    kps format: [[y1, x1, confidence1], [y2, x2, confidence2], ...]
    """
    # Keypoint indices (COCO format)
    NOSE = 0
    LEFT_SHOULDER = 5
    LEFT_ELBOW = 7
    LEFT_WRIST = 9
    RIGHT_SHOULDER = 6
    RIGHT_ELBOW = 8
    RIGHT_WRIST = 10
    LEFT_HIP = 11
    RIGHT_HIP = 12
    LEFT_KNEE = 13
    RIGHT_KNEE = 14
    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16
    
    # Initialize with default values
    results = {
        "left_arm_angle": 0.0,
        "right_arm_angle": 0.0,
        "left_leg_angle": 0.0,
        "right_leg_angle": 0.0,
        "head_tilt": 0.0,
        "torso_angle": 0.0,
        "symmetry_difference": 0.0
    }
    
    try:
        # Convert to numpy array if not already
        kps = np.array(kps)
        
        # Calculate left arm angle (shoulder-elbow-wrist)
        if len(kps) > LEFT_WRIST:
            la = angle(kps[LEFT_SHOULDER][:2], 
                      kps[LEFT_ELBOW][:2], 
                      kps[LEFT_WRIST][:2])
            results["left_arm_angle"] = round(float(la), 2)
        
        # Calculate right arm angle
        if len(kps) > RIGHT_WRIST:
            ra = angle(kps[RIGHT_SHOULDER][:2], 
                      kps[RIGHT_ELBOW][:2], 
                      kps[RIGHT_WRIST][:2])
            results["right_arm_angle"] = round(float(ra), 2)
        
        # Calculate left leg angle (hip-knee-ankle)
        if len(kps) > LEFT_ANKLE:
            ll = angle(kps[LEFT_HIP][:2], 
                      kps[LEFT_KNEE][:2], 
                      kps[LEFT_ANKLE][:2])
            results["left_leg_angle"] = round(float(ll), 2)
        
        # Calculate right leg angle
        if len(kps) > RIGHT_ANKLE:
            rl = angle(kps[RIGHT_HIP][:2], 
                      kps[RIGHT_KNEE][:2], 
                      kps[RIGHT_ANKLE][:2])
            results["right_leg_angle"] = round(float(rl), 2)
        
        # Calculate head tilt (simplified - based on nose position)
        if len(kps) > NOSE:
            # Assuming image height normalized to 1, calculate tilt from vertical
            head_y = kps[NOSE][0]
            results["head_tilt"] = round(abs(head_y - 0.5) * 180, 2)
        
        # Calculate torso angle (difference between hip positions)
        if len(kps) > RIGHT_HIP:
            left_hip_y = kps[LEFT_HIP][0]
            right_hip_y = kps[RIGHT_HIP][0]
            results["torso_angle"] = round(abs(left_hip_y - right_hip_y) * 180, 2)
        
        # Calculate symmetry difference
        results["symmetry_difference"] = round(abs(results["left_arm_angle"] - results["right_arm_angle"]), 2)
    
    except Exception as e:
        print(f"Error in posture analysis: {e}")
    
    return results