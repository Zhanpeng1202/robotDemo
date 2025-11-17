

task = """
Now we want to solve a indoor navigation problem. 
We will first reconstruct the scene based on the input images, so that we can get the camera poses and the 3D point cloud.

You will be asked to do both task and motion plan based on the camera poses and the input images.

"""

example = """
For example, if you are showns some videos, and you are asked to plan a route to the object A,

you can do the following:

1. Find which frame contains the object A. (Starting from the first frame, then plan the route to that frame that containes the object A)
2. We need to do task and motion planning between frame movement.
3. therfore, first describe the first frame, like breifly describe the initial point.
4. then make a plan to the second frame, noted that the movement between camera will be provided in natural language.
for other frame movement, you use the object in the image as reference, such as go to the door, then (turn {direction show in the camera pose},

or, go to the green chair, then turn) 

"""