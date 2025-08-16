import bz2
import os

def extract_bz2():
    """Extract the facial landmarks predictor file"""
    input_file = "shape_predictor_68_face_landmarks.dat.bz2"
    output_file = "shape_predictor_68_face_landmarks.dat"
    
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found!")
        return False
    
    try:
        with bz2.open(input_file, 'rb') as source, open(output_file, 'wb') as target:
            target.write(source.read())
        
        print(f"Successfully extracted {output_file}")
        
        # Remove the compressed file
        os.remove(input_file)
        print(f"Removed {input_file}")
        
        return True
        
    except Exception as e:
        print(f"Error extracting file: {e}")
        return False

if __name__ == "__main__":
    extract_bz2()
