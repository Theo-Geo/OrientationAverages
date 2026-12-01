import numpy as np 
from numba import njit

def wrapper_of(quat_fct, rotation_matrices, *args, **kwargs):
    quat_array = np.array([rotation_matrix_to_quaternion(R) 
                           for R in rotation_matrices])
    return quat_fct(quat_array,*args, **kwargs)

# equivalent to the riemannian metric
@njit
def SO3_metric(quat, quat_ref, euclid:bool=False, deg:bool=False): 
   
    # avoid round off errors 
    product = min(np.abs(quat_ref@quat),1.0)
    
    if euclid: 
        if not deg: return 2*np.sqrt(2*(1-product**2)) 
        else:       return np.rad2deg(2*np.sqrt(2*(1-product)**2))
    else: 
        if not deg: return 2*np.arccos(product)  
        else:       return np.rad2deg(2*np.arccos(product))
    
@njit
def symmetrize_wrt_ref(quat, quat_ref, sym_group:str="orthorhombic", 
                       euclid:bool=False): 
    
    # all equivalent representations of one crystal orientation
    permutations = np.empty((4,4), dtype=float)
    if sym_group == "orthorhombic":
        # q*g_i where gi = {identity, +/-i, +/-j, +/-k }
        # skip identity element
        permutations[0] = np.copy(quat)
        permutations[1] = np.array([-quat[1], quat[0], quat[3],-quat[2]])
        permutations[2] = np.array([-quat[2],-quat[3], quat[0], quat[1]])
        permutations[3] = np.array([-quat[3], quat[2],-quat[1], quat[0]])
            
    elif sym_group =="triclinic": 
        return quat    
    else: raise NotImplementedError(sym_group," is not a valid symmetry group")

    i0:int = 0
    geodesic_0 = np.pi
    for i, qg in enumerate(permutations):
        geodesic = SO3_metric(qg, quat_ref, euclid)
        if geodesic < geodesic_0: 
            geodesic_0 = geodesic
            i0 = i
            
    return permutations[i0]
    

@njit
def rotation_matrix_to_quaternion(rotation_matrix, tolerance=1e-10): 
    
    quaternion = np.empty(4, dtype=float)
    # positive sign convention
    w = 0.5*np.sqrt(np.abs(rotation_matrix[0][0] + rotation_matrix[1][1] + rotation_matrix[2][2] + 1));
    
    if (w >= tolerance):
        quaternion[0] = w;
        quaternion[1] = 1/(4*w)*(rotation_matrix[2][1] - rotation_matrix[1][2]);
        quaternion[2] = 1/(4*w)*(rotation_matrix[0][2] - rotation_matrix[2][0]);
        quaternion[3] = 1/(4*w)*(rotation_matrix[1][0] - rotation_matrix[0][1]);
    else:
        
        quaternion[0] = w;
        quaternion[1] = 0.5*np.sign(rotation_matrix[2][1]-rotation_matrix[1][2] + 1e12)*np.sqrt(np.abs(rotation_matrix[0][0]-rotation_matrix[1][1]-rotation_matrix[2][2]+1));
        quaternion[2] = 0.5*np.sign(rotation_matrix[0][2]-rotation_matrix[2][0]+ 1e12)*np.sqrt(np.abs(-rotation_matrix[0][0]+rotation_matrix[1][1]-rotation_matrix[2][2]+1)); 
        quaternion[3] = 0.5*np.sign(rotation_matrix[1][0]-rotation_matrix[0][1]+ 1e12)*np.sqrt(np.abs(-rotation_matrix[0][0]-rotation_matrix[1][1]+rotation_matrix[2][2]+1));
    return quaternion/np.linalg.norm(quaternion);

@njit
def quaternions_to_rotation_matrix(quat):
    w, x, y, z = quat
    rotation_matrix = np.empty((3,3), dtype=float)  
    rotation_matrix[0,0] = 1 - 2*(y**2 + z**2);
    rotation_matrix[1,1] = 1 - 2*(x**2 + z**2);
    rotation_matrix[2,2] = 1 - 2*(x**2 + y**2);
    
    rotation_matrix[0,1] = 2*(x*y - z*w); 
    rotation_matrix[0,2] = 2*(x*z + y*w);
    rotation_matrix[1,2] = 2*(y*z - x*w);
     
    rotation_matrix[1,0] = 2*(x*y + z*w); 
    rotation_matrix[2,0] = 2*(x*z - y*w);
    rotation_matrix[2,1] = 2*(y*z + x*w);
    
    return rotation_matrix;

#@njit
def axis_angle_to_quaternion(axis, angle):
    assert np.sqrt(np.sum(axis**2))==1
    quat = np.empty(4, dtype=float)
    quat[0] = np.cos(angle/2)
    quat[1:] = np.sin(angle/2)*axis    
    return quat

#@njit
def quaternion_to_axis_angle(quat):
    angle = 2*np.arccos(quat[0])
    if (angle > 1e-12) and (np.abs(angle-2*np.pi) > 1e-12):
        axis = quat[1:]/np.sin(angle/2)
        axis = axis/np.sqrt(np.sum(axis**2))
    else: 
        angle = 0.0
        axis = quat[1:]
    return axis, angle
    
    
    
    
    