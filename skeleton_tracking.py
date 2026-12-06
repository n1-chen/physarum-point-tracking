# automatically reload files to ensure custom files are at current version


#from IPython.display import clear_output

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.collections import LineCollection

import numpy as np
import cv2



from skimage.filters import threshold_isodata, threshold_otsu, threshold_niblack, threshold_sauvola, try_all_threshold
from skimage.morphology import skeletonize, remove_small_objects, dilation, disk
from skimage.util import invert
from scipy.spatial.distance import directed_hausdorff
from scipy.ndimage import center_of_mass, gaussian_filter1d, distance_transform_edt, binary_propagation, gaussian_filter
from scipy.signal import hilbert
from scipy.spatial import cKDTree

from skan import csr
from skan import Skeleton

from tslearn.metrics import frechet_path

import pickle
import os
import warnings





# utility for saving/loading a SkelSeq


def _skeleton_getstate(self):
    # Save all attributes except the Numba wrapper.
    state = self.__dict__.copy()
    state.pop("nbgraph", None)
    return state


def _skeleton_setstate(self, state):
    # Restore saved attributes, then recreate the wrapper.
    self.__dict__.update(state)
    self.nbgraph = csr.csr_to_nbgraph(
        self.graph,
        getattr(self, "pixel_values", None)
    )


Skeleton.__getstate__ = _skeleton_getstate
Skeleton.__setstate__ = _skeleton_setstate



def save_skelseq(skelsq, filename):
    with open(filename, "wb") as f:
        pickle.dump(skelsq, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_skelseq(filename):
    with open(filename, "rb") as f:
        return pickle.load(f)






# --------- image processing -------------


def dark_filter(img):
    '''
    input: image array

    output: darkfilter mask.
        the darkfilter finds the darkest pixel and sets a small radius around that pixel to True. It's basically used to identify the darkest part of the image
        by itself, it's not a real filter, but is intend to be used with binary propagation and other real filters.

    '''
    
    #min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(img)
    min_loc = np.unravel_index(img.argmin(), img.shape)
    darkframe = img == 1000; #set all to false
    darkframe[min_loc] = True #set the darkest pixel to true
    
    # apparently if you set only one pixel to True, it basically gets erased somehow (even though nothing really SHOULD be causing that to be the case)
    # so we're gonna expand it manually a bit

    y = min_loc[0]
    x = min_loc[1]
    for i in np.arange(11):
        for j in np.arange(11):
            darkframe[(y + i - 5, x + j - 5)] = True

    return darkframe

    
def dark_otsu_merged_filter(img, dilation_radius = 20):
    # new variant- find darkest pxiel

    darkframe = dark_filter(img)
    otsu = thresholdFrame(img, "otsu")
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, disk(5)) #remove small noise
    
    otsu = otsu == 0
    
    #isodata = remove_small_objects(isodata, max_size= 3, connectivity = 2)
    mask = binary_propagation(
        input = darkframe,
        structure = disk(dilation_radius),
        mask = otsu
    )
    mask = (~mask).astype(np.uint8)*255
    return mask




def remove_timestamp(img, rows = None, cols = None):
    if rows is None or cols is None:
        return img #do nothing
    
    cols = list(cols)
    rows = list(rows)
    
    for i in range(len(rows)):
        if rows[i] == "max":
            rows[i] = np.shape(img)[0]
        if cols[i] == "max":
            cols[i] = np.shape(img)[1]
    img[rows[0]:rows[1], cols[0]:cols[1]] = 255
    return img

def prune_small_branches(skeleton, threshold):
    #small branch pruning: code taken from https://github.com/jni/skan/issues/78
    # and updated to modern Skan

    '''
    inputs:
    skeleton = skan.Skeleton object
    threshold = threshold to prune. 

    '''
    
    #add in a loop; if you prune a path you may also change a different branch to a terminal branch.
    while True:
        stats = csr.summarize(skeleton, separator = "_")
        to_prune = []
        for ii in range(np.size(stats, axis=0)):
            if stats.at[ii,'branch_distance'] < threshold and stats.at[ii,'branch_type'] == 1:
                to_prune.append(ii) #log the branch as something to prune
        if len(to_prune) > 0:
            skeleton = skeleton.prune_paths(to_prune)
        else:
            return skeleton




def path_distance(path1, path2):
    return directed_hausdorff(np.asarray(path1), np.asarray(path2))





def processSkel(num, 
                input_folder = "E:/diana data/", 
                file_prefix = "MP_canvas_",
                file_ext = ".tif",
                number_length = 5,
                timestamp_rows = None,
                timestamp_cols = None,
                opening_radius = 25, 
                min_branch = 20):
    # takes in an image and returns a Skeleton object.
    # skeletonization is done using a hybrid otsu-based filter.
    # realistically you probably aren't calling this directly, and the SkelSeq object will call it for you.
    '''
    num: index number of the image
    input_folder: where to find the image files
    file_prefix: everything before the number
    file_ext: extension fo the file
    number_length: the number is usually padded with zeros in the filename; how many digits are there total?

    opening_radius: controls how much we open the image to smooth out grainy edges.
    min_branch: prune any branch under min_branch pixels long
    

    '''

    if type(num) != str:
        num = f"{num:0{number_length}}" #cast it into an int with the correct amount of padding
    imgfile = os.path.join(input_folder, file_prefix + num + file_ext)
    if not os.path.isfile(imgfile):
        raise FileNotFoundError(f"No file found at {imgfile}; please check settings and retry")
    img = cv2.imread(imgfile)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = remove_timestamp(img, timestamp_rows, timestamp_cols)

    mask = dark_otsu_merged_filter(img, 25)
    mask = dilation(mask, disk(10))
    
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, disk(opening_radius)) # open the image to smooth out grainy edges
    primitive_skeleton = skeletonize(invert(mask)) # skeletonization is currently the major time sink (takes about 30s per image)
    cleaned_skeleton = remove_small_objects(primitive_skeleton, max_size = 25, connectivity = 2) #connectivity controls whether diagonals count

    skel = Skeleton(cleaned_skeleton, source_image = img) #unfortunately no choice but to store image, even though it's very costly in memory.
    
    skel = prune_small_branches(skel, min_branch) 


    skel.mask = mask #store the mask too

    return skel





def hd_dist_arr(skel1, skel2):
    n1 = skel1.n_paths
    n2 = skel2.n_paths
    hd12 = np.zeros((n1, n2))
    hd21 = np.zeros((n2, n1))

    for i in np.arange(n1):
        for j in np.arange(n2):
            hd12[i][j] = path_distance(skel1.path_coordinates(i), skel2.path_coordinates(j))[0]
            hd21[j][i] = path_distance(skel2.path_coordinates(j), skel1.path_coordinates(i))[0]
    return hd12, hd21




def path_relation_mx(skel1, skel2, center_dist = -1, hdarr = ""):
    '''
    input:
    skel1, skel2: Skan Skeleton objects
    center_dist: how much the skeleton has shifted. If not provided, will calculate it manually.
    hdarr: a matrix computing distances from paths in skel1 to skel2; can be generated from hd_dist_arr(). If not provided, is automatically generated.
    rows should be paths from skel1l; cols are paths from 2; hdarr[i,j] is the hausdorff distance from path i of skel1 to path j of skel2.
    remember hausdorff distance is not symmetric.

    '''
    # NOT SYMMETRIC
    n1 = skel1.n_paths
    n2 = skel2.n_paths
    pr1 = np.zeros((n1, n2))

    
    if hdarr == "":
        hdarr = hd_dist_arr(skel1, skel2)[0] # if no hd matrix provided, generate one.
    if center_dist == -1:
        center1 = np.array(center_of_mass(skel1.skeleton_image))
        center2 = np.array(center_of_mass(skel2.skeleton_image))
        
        disp = center2 - center1
        center_dist = np.linalg.norm(disp)

    center_dist = center_dist * 0.25 # let's try this- it seems like center_dist adjustment has actually been fairly unnecessary.
    
    for i in np.arange(skel1.n_paths):
        #let's handle relations between slide 1 -> slide 2 first.
        dist = hdarr[i]
        mindex = np.argmin(dist)
        minval = dist[mindex]
        #three criteria to count:
        # - distance must be under a threshold
        # - distance must also be small relative to path lengths
        smallerpathlen = min(skel1.distances[i], skel2.distances[mindex])
        if minval <= center_dist + 75 and minval <= center_dist + smallerpathlen * 0.5:
            pr1[i, mindex] = 1

    return pr1

    

def stitch_paths(paths, indices=None):
    max_tolerance = 100
    paths = [np.asarray(p) for p in paths]

    if indices is None or len(indices) == 0:
        indices = list(range(len(paths)))
    else:
        indices = list(indices)

    if not paths or len(paths) != len(indices):
        raise ValueError("Provide nonempty paths and one index per path.")
    if any(len(p) == 0 for p in paths):
        raise ValueError("Cannot stitch an empty path.")


    order = [0]
    orient = [True] * len(paths)
    remaining = set(range(1, len(paths)))
    while remaining:
        first_path, last_path = paths[order[0]], paths[order[-1]]
        left = first_path[0] if orient[order[0]] else first_path[-1]
        right = last_path[-1] if orient[order[-1]] else last_path[0]

        # every way a remaining path could attach: (gap, path, side, keep orientation)
        options = []
        for j in remaining:
            p = paths[j]
            options += [(np.linalg.norm(p[-1] - left), j, "left", True),
                        (np.linalg.norm(p[0] - left), j, "left", False),
                        (np.linalg.norm(p[0] - right), j, "right", True),
                        (np.linalg.norm(p[-1] - right), j, "right", False)]
        gap, j, side, forward = min(options, key=lambda o: o[0])
        if gap > max_tolerance:
            print(f"stitch_paths: {[indices[k] for k in sorted(remaining)]} of group "
                  f"{indices} don't join the chain (nearest gap {gap:.0f} px)")
            break
        orient[j] = forward
        if side == "left":
            order.insert(0, j)
        else:
            order.append(j)
        remaining.remove(j)
    
    pieces = [
        paths[j] if orient[j] else paths[j][::-1]
        for j in order
    ]

    return (
        np.concatenate(pieces),
        [indices[j] for j in order],
        [orient[j] for j in order],
    )

    
                        
def stitch_paths_skel(skel, indices):
    paths = [skel.path_coordinates(i) for i in indices]
    return stitch_paths(paths, indices)



def same_direction(path_a, path_b, n_samples = 50):
    # LLM generated helper function
    def resample(p):
        p = np.asarray(p, float)
        if len(p) == 1:
            return np.repeat(p, n_samples, axis=0)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        if s[-1] == 0:
            return np.repeat(p[:1], n_samples, axis=0)
        t = np.linspace(0, s[-1], n_samples)
        return np.stack([np.interp(t, s, p[:, d]) for d in range(p.shape[1])], axis=1)
    a, b = resample(path_a), resample(path_b)
    return np.linalg.norm(a - b, axis=1).mean() <= np.linalg.norm(a - b[::-1], axis=1).mean()


def correspondence_func(skel1, skel2, group1, group2, max_slope = 8.0, shift = None):
    
    larger= 0
    flip2 = False # LLM
    success = False
    with warnings.catch_warnings(action="error", category=RuntimeWarning):
        while not success:
            if max_slope >= 1000:
                raise RuntimeError("Max slope too large; can't find valid frechet pairing")
            try:
    
                if type(group1) == int:
                    group1 = [group1]
                if type(group2) == int:
                    group2 = [group2]
                if len(group1) == 1 and len(group2) == 1:
                    p1 = group1[0]
                    p2 = group2[0]
                    path1 = skel1.path_coordinates(p1)
                    path2 = skel2.path_coordinates(p2)
                    if shift is not None:
                        path2 = path2 - shift
                    flip2 = not same_direction(path1, path2) #LLM
                    if flip2:
                        path2 = path2[::-1]
                    path = (frechet_pairs(path1, path2, max_slope), None)
                    #path = frechet_path(path1, path2, be = "numpy", global_constraint = "itakura", itakura_max_slope=max_slope)
                    indices = [p1]
                    orient = [True]
                    larger = 0
                elif len(group1) == 1 and len(group2) > 1:
                    path1 = skel1.path_coordinates(group1[0])
                    path2, indices, orient = stitch_paths_skel(skel2, group2)
                    if shift is not None:
                        path2 = path2 - shift
                    if not same_direction(path1, path2): # LLM
                        path2, indices, orient = path2[::-1], indices[::-1], [not o for o in orient[::-1]]
                    #path = frechet_path(path1, path2, be = "numpy", global_constraint = "itakura", itakura_max_slope=max_slope)
                    path = (frechet_pairs(path1, path2, max_slope), None)
                    larger = 2
                elif len(group1) > 1 and len(group2) == 1:
                    path2 = skel2.path_coordinates(group2[0])
                    if shift is not None:
                        path2 = path2 - shift
                    path1, indices, orient = stitch_paths_skel(skel1, group1)
                    if not same_direction(path2, path1):
                        path1, indices, orient = path1[::-1], indices[::-1], [not o for o in orient[::-1]]
                    path = (frechet_pairs(path1, path2, max_slope), None)
                    #path = frechet_path(path1, path2, be = "numpy", global_constraint = "itakura", itakura_max_slope=max_slope)
                    larger = 1
                else:
                    path = -1
                    raise RuntimeError("Something is wrong; pairing of paths has reached extremely aberrant case.")
                    print("SOMETHING IS WRONG")
                success = True
            except RuntimeWarning:
                max_slope += 2
                print("No feasible correspondence; increasing max slope to " + str(max_slope) + " and trying again")
            



    
    
    if larger == 0:
        m = len(path2)
        new_path = [(i, m - 1 - j) if flip2 else (i, j) for i, j in path[0]]
        paths = [new_path]
        pairing = [(group1[0], group2[0])]
        abspath = [([group1[0], i], [group2[0], j]) for i, j in new_path] # LLM bugfix
        #abspath = [([group1[0], path[0][i][0]], [group2[0], path[0][i][1]]) for i in range(len(path[0]))]


        # note- following code bugfixed by gpt. needs review.
    if larger == 1:
        start = 0
        paths = []
        abspath = []

        for k in range(len(indices)):
            ind = indices[k]
            n = len(skel1.path_coordinates(ind))

            # Select by source vertex index, not pairing-row position.
            selected_pairs = [
                (i, j) for i, j in path[0]
                if start <= i < start + n
            ]

            if orient[k]:
                new_path = [(i - start, j) for i, j in selected_pairs]
            else:
                new_path = [
                    (n - 1 - (i - start), j)
                    for i, j in selected_pairs
                ]

            abspath_new = [
                ([ind, i], [group2[0], j])
                for i, j in new_path
            ]

            abspath += abspath_new
            paths.append(new_path)
            start += n

        pairing = [(i, group2[0]) for i in indices]

    if larger == 2:
        start = 0
        paths = []
        abspath = []

        for k in range(len(indices)):
            ind = indices[k]
            n = len(skel2.path_coordinates(ind))

            # The stitched path is on the target side: select by j.
            selected_pairs = [
                (i, j) for i, j in path[0]
                if start <= j < start + n
            ]

            if orient[k]:
                new_path = [(i, j - start) for i, j in selected_pairs]
            else:
                new_path = [
                    (i, n - 1 - (j - start))
                    for i, j in selected_pairs
                ]

            abspath_new = [
                ([group1[0], i], [ind, j])
                for i, j in new_path
            ]

            abspath += abspath_new
            paths.append(new_path)
            start += n

        pairing = [(group1[0], i) for i in indices]
    
        
    return paths, pairing, abspath #returns the necessary mapping information.



def correspond_paths(pr1, pr2):

    def rel_lookup(skelid, path, pathmx1, pathmx2):
        if skelid == 1:
            return np.where(pathmx1[path] == 1)[0]
        elif skelid == 2:
            return np.where(pathmx2[:,path] == 1)[0]
    
    accounted_1 = []
    accounted_2 = []
    pairings = []
    target = list(range(len(pr1)))
    i = 0

    #print("Target = " + str(target))
    #while sorted(accounted_1) != target and i <= 100: 
    while i < pr1.shape[0]:
        #print("accounted_1 = " + str(sorted(accounted_1)))
        if i in accounted_1:
            i += 1
        else:
            p1 = i
            # check the arrays
            assoc_to = rel_lookup(1, p1, pr1, pr2).tolist()
            assoc_by = np.where(pr2[:,p1] == 1)[0].tolist()
        
            n_to = len(assoc_to)
            n_by = len(assoc_by)
        
            if n_to == 0 and n_by == 0:
                # Case 1
                pairings.append((p1, -1))
                accounted_1.append(p1)
            elif n_by > 1:
                accounted_1.append(p1)
                pairings.append((p1, assoc_by))
                for k in assoc_by:
                    #pairings.append((p1, k))
                    accounted_2.append(k)
                    
            elif n_to == 1:
                p2 = assoc_to[0]
                p2_assoc_by = np.where(pr1[:,p2] == 1)[0].tolist() #what other paths from skel1 are associated to p2?
                if len(p2_assoc_by) == 1:
                    pairings.append((p1, p2))
                    accounted_1.append(p1)
                    accounted_2.append(p2)
                elif len(p2_assoc_by) > 1:
                    pairings.append((p2_assoc_by, p2))
                    for k in p2_assoc_by:
                        #pairings.append((k, p2))
                        accounted_1.append(k)
                    accounted_2.append(p2)
            elif n_by == 1: #basically this is just error catching- the only time p1 is associated to nothing and one thing is associated to it is if there is supposed to be a 1-1 correspondence but some error in distance metric failed to catch it.
                p2 = assoc_by[0]
                accounted_1.append(p1)
                accounted_2.append(p2)
                pairings.append((p1, p2))
    
            else:
                accounted_1.append(p1)
                print("Something went wrong with " + str(p1))  
    
    
    for k in list(range(pr1.shape[1])):
        if k not in accounted_2:
            pairings.append((-1, k))
            accounted_2.append(k)

    return pairings

def correspond_all_points(skel1, skel2):
    center1 = np.array(center_of_mass(skel1.skeleton_image))
    center2 = np.array(center_of_mass(skel2.skeleton_image))
    
    displacement = center2 - center1
    center_dist = np.linalg.norm(displacement)

    pr1 = path_relation_mx(skel1, skel2, center_dist = center_dist)
    pr2 = path_relation_mx(skel2, skel1, center_dist = center_dist)
    
    pairings = correspond_paths(pr1, pr2)

    path_corr = {}
    for pair in pairings:
        group1 = pair[0]
        group2 = pair[1]
        if pair[0] != -1 and pair[1] != -1:
            x, y, abspath = correspondence_func(skel1, skel2, pair[0], pair[1], shift = displacement)
            for p in abspath:
                path_corr[tuple(p[0])] = tuple(p[1])
        elif pair[1] == -1:
            # this is a case where a path from skel1 vanishes, so we actually need to handle it properly.
            if type(group1) == int:
                group1 = [group1]
            for k in group1:
                for ind in range(len(skel1.path_coordinates(k))):
                    path_corr[(k,ind)] = (-1,-1)

    for p in range(skel1.n_paths): #ensure any missing points are set to (-1, -1)
        for ind in range(len(skel1.path_coordinates(p))):
            if (p, ind) not in path_corr:
                path_corr[(p, ind)] = (-1, -1)
    return path_corr
    


def generate_intensity_radial_maps(skel, sigma):
    gauss_img = adj_gaussian_filter_skel(skel, sigma = sigma)
    dist = distance_transform_edt(skel.mask == 0)   # physarum is 0 in skel.mask

    synthetic = getattr(skel, "synthetic_pixels", None) or set()
    intensity_map = {}
    radial_map = {}
    for p in range(skel.n_paths):
        coords = np.asarray(skel.path_coordinates(p)).astype(np.intp)
        rows, cols = coords[:, 0], coords[:, 1]
        intensity = gauss_img[rows, cols]
        radial = dist[rows, cols]
        if synthetic:
            is_synth = np.fromiter(((r, c) in synthetic
                                    for r, c in zip(rows.tolist(), cols.tolist())),
                                   dtype = bool, count = len(rows))
            intensity = np.where(is_synth, 255, intensity)
            radial = np.where(is_synth, 0.0, radial)
        keys = [(p, i) for i in range(len(rows))]
        intensity_map.update(zip(keys, intensity.tolist()))
        radial_map.update(zip(keys, radial.tolist()))
    return intensity_map, radial_map
        

def adj_gaussian_filter_skel(skel, sigma = 5):
    return adj_gaussian_filter(skel.source_image, skel.mask, sigma)


def adj_gaussian_filter(img, mask, sigma = 5):
    boomask = mask.astype(bool)
    invmask = ~boomask
    flmask = invmask.astype(float)
     # convolution code edited from https://stackoverflow.com/questions/59685140/python-perform-blur-only-within-a-mask-of-image
    filt_img = gaussian_filter(img * flmask, sigma = sigma)
    weights = gaussian_filter(flmask, sigma = sigma)
    filt_img /= weights
    # after normalized convolution, you can choose to delete any data outside the mask:
    filt_img *= flmask
    
    filt_img = np.nan_to_num(filt_img, posinf = 255).astype(int)
    filt_img[boomask] = 255
    return filt_img




def generate_pt_assoc(skel):
    skelind = []
    skelpts = []
    skel.n_paths
    point_assoc = {} #dictionary; stores array of points 'owned' by each skeletal point.
    
    for p in range(skel.n_paths):
        path = skel.path_coordinates(p)
        for ind in range(len(path)):
            skelind.append((p, ind))
            skelpts.append(path[ind])
            point_assoc[(p, ind)] = []
            
    
    skelpts = np.array(skelpts)
    
    for r in range(np.shape(skel.mask)[0]):
        for c in range(np.shape(skel.mask)[1]):
            if skel.mask[r,c] == 0:
                pt = (r, c)
                dist = np.linalg.norm(skelpts - pt, axis=1)
                mindex = np.argmin(dist)
                near_ind = skelind[mindex]
                point_assoc[near_ind].append(pt)
    return point_assoc



def interpolate_nan(arr):
    arr = np.array(arr)
    
    nanind = np.isnan(arr)
    
    
    i = len(nanind) - 1
    while(nanind[i]):
        i -= 1

    arr = arr[0:i+1] #slice off trailing NAN
    nanind = nanind[0:i+1]
    #note: I _think_ the way the repair_flicker is handled we should never have trailing or leading NAN anyway.

    xind = np.arange(len(arr))

    nan_coord = xind[nanind]
    good_coord = xind[~nanind]
    good_vals = arr[~nanind]

    arr[nanind] = np.interp(nan_coord, good_coord, good_vals)
    return arr
    



# ---------------- SkelSeq Class ----------------

#SkelSeq class; for storing sequences of skeletons
class SkelSeq:
    def __init__(self, seq = None):
        if seq == None:
            self.seq = []
        else:
            for skel in seq:
                skel.point_correspondence = None
            self.seq = seq #store a list
        self.n_skel = len(self.seq)

    def _update_nskel(self):
        self.n_skel = len(self.seq)

    def append_skel(self, skel):
        if self.seq:
            if not type(self.seq[-1].point_correspondence) is dict:
                self.seq[-1].point_correspondence = None
                
        skel.point_correspondence = None
        self.seq.append(skel)
        self._update_nskel()


    def append_skel_by_num(self, 
                           num, 
                           input_folder, 
                           file_prefix, 
                           file_ext, 
                           number_length, 
                           timestamp_rows = None, 
                           timestamp_cols = None,
                           opening_radius = 25,
                           min_branch = 20
                          ):
        '''
        num is either a single integer, a string (containing an integer), or a list of ints/strings

        '''
        if type(num) != list:
            num = [num]
        for n in num:
            print(n)
            self.append_skel(processSkel(
                                        n, 
                                        input_folder, 
                                        file_prefix, 
                                        file_ext, 
                                        number_length, 
                                        timestamp_rows, 
                                        timestamp_cols,
                                        opening_radius,
                                        min_branch
                
                                )
                            )

        self._update_nskel()

    def repair_flicker(self, tolerance = 1, present_px = 6, min_gap_px = 12,
                       tip_return_frac = 0.5, snap_to_image = False,
                       return_frac = 0.85, anchor_px = None, max_detour = 1.25,
                       verbose = True):
        '''
        LLM generated code- placeholder; needs review.
        Fill in skeleton segments that vanish for up to `tolerance` frames and
        then come back ("flicker"), so point tracking is not cut at the gap.

        Run this right after the skeletons are built, BEFORE
        generate_skeleton_point_correspondences / generate_all_measurements:
        each patched frame is rebuilt as a new Skeleton, so its path numbering
        changes. Only skel.mask is carried over to the rebuilt skeleton.

        Frames are processed in order; frame k is compared with frame k-1
        (already repaired). A stretch of a frame k-1 path with no frame-k
        skeleton within present_px is a candidate gap. It is patched only if it
        is back in some frame k+t with t <= tolerance. Kinds of gap:
            interior - both ends still attach to frame k's skeleton
            tip      - the gap includes a free end; the tip position is
                       interpolated between frames k-1 and k+t
            junction - the gap includes a junction that also vanished; every
                       branch at it is patched to one shared, interpolated point
        Patch geometry: the frame k-1 and k+t curves are resampled by arc length
        and blended with weight 1/(t+1), then shifted onto frame k's
        attachment points.

        parameters
        tolerance: max number of consecutive frames a segment may be missing.
        present_px: a point counts as present in another frame if that frame's
            skeleton has a pixel within this distance.
        min_gap_px: gaps shorter than this (arc length, px) are ignored.
        tip_return_frac: a tip counts as back in frame k+t if k+t covers at
            least this fraction of the missing stretch, continuously from its base.
        snap_to_image: if True, route each patch along the darkest path in the
            source image, within present_px of the interpolated curve.
        return_frac: fraction of an interior/junction gap's points that must be
            present again in frame k+t.
        anchor_px: how far a frame k-1 junction may be from frame k's skeleton
            and still act as an attachment point (the centerline shifts when a
            branch vanishes). Default 3 * present_px.
        max_detour: an interior gap is skipped if frame k's skeleton already
            connects its two ends by a route shorter than max_detour * gap
            length (the tube was re-routed, not lost).
        verbose: also print the patch kinds and why other candidate gaps were skipped.

        sets
        skel.synthetic_pixels: set of (row, col) pixels added to that skeleton.
        self.flicker_log: list of dicts, one per patch.
        '''
        from scipy.sparse.csgraph import dijkstra
        from scipy.ndimage import distance_transform_edt
        from skimage.draw import line as draw_line
        from skimage.morphology import thin
        from skimage.graph import route_through_array

        if anchor_px is None:
            anchor_px = 3 * present_px
        n = self.n_skel
        for skel in self.seq:
            if not hasattr(skel, "synthetic_pixels"):
                skel.synthetic_pixels = set()
        if not hasattr(self, "flicker_log"):
            self.flicker_log = []

        stale = [a for a in ("point_correspondence", "intensity_map", "radial_map", "mass_map",
                             "splits", "tube_points")
                 if any(isinstance(getattr(s, a, None), (dict, list)) for s in self.seq)]
        if stale:
            print("repair_flicker: " + ", ".join(stale) + " already exist and will be stale for "
                  "patched frames; regenerate them afterwards "
                  "(generate_skeleton_point_correspondences(force = True), etc.).")

        # ------------------------------------------------------------ helpers
        cache = {}
        def info(f):
            # skeleton pixels of frame f; only node ids that lie on paths are real
            if f not in cache:
                s = self.seq[f]
                nodes = np.unique(s.paths.indices)
                coords = s.coordinates[nodes]
                cache[f] = {"nodes": nodes, "coords": coords,
                            "tree": cKDTree(coords), "lookup": None}
            return cache[f]

        def nearest(f, pts):
            # distance, node id and pixel coordinates of frame f's nearest skeleton pixel
            I = info(f)
            d, j = I["tree"].query(np.atleast_2d(np.asarray(pts, float)))
            return d, I["nodes"][j], I["coords"][j]

        def lookup(f):
            # node id -> [(path, index along path)]
            I = info(f)
            if I["lookup"] is None:
                s, lk = self.seq[f], {}
                for p in range(s.n_paths):
                    for i, node in enumerate(s.path(p)):
                        lk.setdefault(int(node), []).append((p, i))
                I["lookup"] = lk
            return I["lookup"]

        def arclen(c):
            c = np.asarray(c, float)
            if len(c) < 2:
                return np.zeros(len(c))
            return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(c, axis = 0), axis = 1))])

        def resample(c, m):
            c = np.asarray(c, float)
            s = arclen(c)
            if len(c) == 1 or s[-1] == 0:
                return np.repeat(c[:1], m, axis = 0)
            t = np.linspace(0, s[-1], m)
            return np.stack([np.interp(t, s, c[:, d]) for d in range(c.shape[1])], axis = 1)

        def warp(c, d0, d1):
            # displacement d0 at the start, d1 at the end, linear in arc length between
            u = arclen(c)
            u = u / u[-1] if u[-1] > 0 else np.zeros(len(c))
            return c + (1 - u)[:, None] * d0 + u[:, None] * d1

        def runs(mask):
            # maximal runs of True, as inclusive (start, end) pairs
            dm = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
            return list(zip(np.flatnonzero(dm == 1), np.flatnonzero(dm == -1) - 1))

        def rasterize(curve, shape):
            # minimal 8-connected pixel chain through the curve's points
            pts = np.rint(np.asarray(curve, float)).astype(int)
            pts[:, 0] = np.clip(pts[:, 0], 0, shape[0] - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, shape[1] - 1)
            chain = [tuple(pts[0])]
            for a, b in zip(pts[:-1], pts[1:]):
                rr, cc = draw_line(a[0], a[1], b[0], b[1])
                for q in zip(rr[1:].tolist(), cc[1:].tolist()):
                    # drop pixels the new one makes redundant (corners, backtracking)
                    while len(chain) >= 2 and max(abs(chain[-2][0] - q[0]), abs(chain[-2][1] - q[1])) <= 1:
                        chain.pop()
                    if chain[-1] != q:
                        chain.append(q)
            return np.array(chain)

        def snap(chain, img):
            # cheapest (darkest) route between the chain's ends, kept within present_px of it
            img = np.asarray(img)
            pad = int(np.ceil(present_px)) + 2
            r0, c0 = np.maximum(chain.min(axis = 0) - pad, 0)
            r1, c1 = np.minimum(chain.max(axis = 0) + pad + 1, img.shape[:2])
            crop = img[r0:r1, c0:c1].astype(float)     # crop first: the full frame is large
            if crop.ndim == 3:
                crop = crop.mean(axis = 2)
            cost = (crop - crop.min()) / (np.ptp(crop) + 1e-9) + 0.05
            off_chain = np.ones(crop.shape, bool)
            off_chain[chain[:, 0] - r0, chain[:, 1] - c0] = False
            cost[distance_transform_edt(off_chain) > present_px] = 1e6
            route, _ = route_through_array(cost, tuple(chain[0] - [r0, c0]), tuple(chain[-1] - [r0, c0]),
                                           fully_connected = True, geometric = True)
            return rasterize(np.array(route) + [r0, c0], img.shape)

        def future_curve(f, A, kind):
            # the stretch of frame f's skeleton matching A (ordered base -> far end), or None
            s, lk = self.seq[f], lookup(f)
            n0 = int(nearest(f, A[:1])[1][0])
            if kind == "tip":
                best = None
                for q, i0 in lk.get(n0, []):
                    nodes_q = s.path(q)
                    for iend in (0, len(nodes_q) - 1):
                        if iend != i0 and s.degrees[nodes_q[iend]] == 1:
                            seg = (s.coordinates[nodes_q[i0:iend + 1]] if iend > i0
                                   else s.coordinates[nodes_q[iend:i0 + 1]][::-1])
                            gap = np.linalg.norm(seg[-1] - A[-1])
                            if best is None or gap < best[0]:
                                best = (gap, seg)
                return None if best is None else best[1]
            n1 = int(nearest(f, A[-1:])[1][0])
            ends1 = dict(lk.get(n1, []))
            for q, i0 in lk.get(n0, []):
                if q in ends1 and ends1[q] != i0:
                    i1, nodes_q = ends1[q], s.path(q)
                    return (s.coordinates[nodes_q[i0:i1 + 1]] if i1 > i0
                            else s.coordinates[nodes_q[i1:i0 + 1]][::-1])
            return None

        def clean_join(img, center, r = 2):
            # thin a small window around a join to remove redundant (corner) pixels
            R = r + 1
            r0, c0 = max(center[0] - R, 0), max(center[1] - R, 0)
            r1, c1 = min(center[0] + R + 1, img.shape[0]), min(center[1] + R + 1, img.shape[1])
            thinned = thin(img[r0:r1, c0:c1])
            ir0, ic0 = max(center[0] - r, 0), max(center[1] - r, 0)
            ir1, ic1 = min(center[0] + r + 1, img.shape[0]), min(center[1] + r + 1, img.shape[1])
            img[ir0:ir1, ic0:ic1] = thinned[ir0 - r0:ir1 - r0, ic0 - c0:ic1 - c0]

        # --------------------------------------------------------- main loop
        skipped = {"no return": 0, "no attachment": 0, "too short": 0, "tip moved": 0,
                   "re-routed": 0, "touches skeleton": 0}
        frames_patched, total_points = 0, 0
        kinds_count = {"interior": 0, "tip": 0, "junction": 0}

        for k in range(1, n):
            future = list(range(k + 1, min(k + tolerance, n - 1) + 1))
            if not future:
                break  # a gap can only be confirmed if a later frame exists
            ref, cur = self.seq[k - 1], self.seq[k]
            shape = np.asarray(cur.skeleton_image).shape
            cands = []

            # ---- 1. find gaps: frame k-1 path stretches with nothing nearby in frame k
            for p in range(ref.n_paths):
                nodes_p = ref.path(p)
                pts = ref.coordinates[nodes_p]
                m = len(pts)
                if m < 2:
                    continue
                d = nearest(k, pts)[0]

                def classify(touches, idx):
                    # what one end of a gap attaches to in frame k
                    if not touches:
                        return "anchor"           # bounding point is present in frame k
                    deg = ref.degrees[nodes_p[idx]]
                    if deg == 1:
                        return "tip"
                    if deg >= 3:
                        return "anchor" if d[idx] <= anchor_px else "junction"
                    return None

                for s, e in runs(d > present_px):
                    lo, hi = (s - 1 if s > 0 else 0), (e + 1 if e < m - 1 else m - 1)
                    k0, k1 = classify(s == 0, lo), classify(e == m - 1, hi)

                    A, run_pts = pts[lo:hi + 1], pts[s:e + 1]
                    if k0 == "anchor" and k1 == "anchor":
                        kind, base_relaxed = "interior", False
                    elif k0 == "anchor" and k1 in ("tip", "junction"):
                        kind, base_relaxed = k1, s == 0
                    elif k1 == "anchor" and k0 in ("tip", "junction"):
                        kind, base_relaxed = k0, e == m - 1
                        A, run_pts = A[::-1], run_pts[::-1]
                    else:
                        skipped["no attachment"] += 1
                        continue
                    if arclen(A)[-1] < min_gap_px:
                        skipped["too short"] += 1
                        continue

                    # ---- 2. does it come back within tolerance frames?
                    t_ret = None
                    for t, f in enumerate(future, start = 1):
                        ok = nearest(f, run_pts)[0] <= present_px
                        if kind == "tip":
                            covered = len(ok) if ok.all() else int(np.argmin(ok))
                            back = covered / len(ok) >= tip_return_frac
                        else:
                            back = ok.mean() >= return_frac
                        if back:
                            t_ret = t
                            break
                    if t_ret is None:
                        skipped["no return"] += 1
                        continue

                    # ---- 3. a tip must have retracted, not moved sideways
                    if kind == "tip" and not base_relaxed:
                        nontip = 0 if k1 == "tip" else m - 1
                        base_arc = (arclen(pts[:s])[-1] if k1 == "tip" else arclen(pts[e + 1:])[-1])
                        if ref.degrees[nodes_p[nontip]] >= 3 and base_arc <= anchor_px:
                            base_relaxed = True       # whole branch gone; base sits on a merged path
                        else:
                            a0_node = int(nearest(k, A[:1])[1][0])
                            dist = dijkstra(cur.graph, directed = False, indices = a0_node,
                                            limit = 2 * present_px)
                            if not np.any(cur.degrees[np.isfinite(dist)] == 1):
                                skipped["tip moved"] += 1
                                continue

                    # ---- 4. interpolated curve: blend frames k-1 and k+t
                    B = future_curve(k + t_ret, A, kind)
                    if B is not None and len(B) >= 2:
                        LA, LB = arclen(A)[-1], arclen(B)[-1]
                        plausible = (LB <= 3 * LA + present_px) if kind == "tip" else (0.5 * LA <= LB <= 2 * LA)
                        if not plausible:
                            B = None
                    else:
                        B = None
                    alpha = 1.0 / (t_ret + 1)
                    mpts = max(len(A), 0 if B is None else len(B), 2)
                    C = resample(A, mpts)
                    if B is not None:
                        C = (1 - alpha) * C + alpha * resample(B, mpts)

                    a0 = nearest(k, A[:1])[2][0].astype(float)
                    a1 = nearest(k, A[-1:])[2][0].astype(float) if kind == "interior" else None
                    cands.append({"kind": kind, "C": C, "a0": a0, "a1": a1, "free": A[-1],
                                  "base_relaxed": base_relaxed, "t": t_ret, "path": p,
                                  "used_future": B is not None})
            # ---- 1b. small gaps: two free ends in frame k, close together, that frame k-1
            #      joins by a short stretch of one path. Gap points are too close to the
            #      stubs for the distance test above, so check this by topology instead.
            I = info(k)
            tip_nodes = I["nodes"][cur.degrees[I["nodes"]] == 1]
            bridge_px = 2 * present_px + min_gap_px   # wider gaps are caught by step 1
            done = [c[key] for c in cands for key in ("a0", "a1") if c[key] is not None]
            tip_xy = cur.coordinates[tip_nodes].astype(float)
            pairs = cKDTree(tip_xy).query_pairs(bridge_px) if len(tip_nodes) >= 2 else set()
            for i, j in sorted(pairs):
                a, b = tip_xy[i], tip_xy[j]
                if any(min(np.linalg.norm(a - q), np.linalg.norm(b - q)) <= present_px for q in done):
                    continue                          # already a candidate from step 1
                dr, nr, _ = nearest(k - 1, [a, b])
                if np.any(dr > present_px):
                    continue
                lk = lookup(k - 1)
                ends_b = dict(lk.get(int(nr[1]), []))
                route = None
                for q, ia in lk.get(int(nr[0]), []):
                    if q in ends_b and ends_b[q] != ia:
                        ib, nodes_q = ends_b[q], ref.path(q)
                        route = (ref.coordinates[nodes_q[ia:ib + 1]] if ib > ia
                                 else ref.coordinates[nodes_q[ib:ia + 1]][::-1])
                        p_route = q
                        break
                if route is None or arclen(route)[-1] > 2 * bridge_px:
                    continue
                L = arclen(route)[-1]
                dist = dijkstra(cur.graph, directed = False, indices = int(tip_nodes[i]),
                                limit = max_detour * L + present_px)
                if np.isfinite(dist[tip_nodes[j]]):
                    continue                          # the two ends are already joined in frame k
                t_ret = None
                for t, f in enumerate(future, start = 1):
                    df, nf, _ = nearest(f, [a, b])
                    if np.all(df <= present_px):
                        dist = dijkstra(self.seq[f].graph, directed = False, indices = int(nf[0]),
                                        limit = max_detour * L + 2 * present_px)
                        if np.isfinite(dist[nf[1]]):
                            t_ret = t
                            break
                if t_ret is None:
                    skipped["no return"] += 1
                    continue
                B = future_curve(k + t_ret, route, "interior")
                if B is not None and not (len(B) >= 2 and arclen(B)[-1] <= 2 * L + 2 * present_px):
                    B = None
                alpha = 1.0 / (t_ret + 1)
                mpts = max(len(route), 0 if B is None else len(B), 2)
                C = resample(route, mpts)
                if B is not None:
                    C = (1 - alpha) * C + alpha * resample(B, mpts)
                cands.append({"kind": "interior", "C": C, "a0": a, "a1": b, "free": route[-1],
                              "base_relaxed": False, "t": t_ret, "path": p_route,
                              "used_future": B is not None, "small": True})
                done += [a, b]

            
            # ---- 5. vanished junctions: all branches meet at one interpolated point
            junc = [c for c in cands if c["kind"] == "junction"]
            while junc:
                c0 = junc.pop(0)
                near = [np.linalg.norm(c["free"] - c0["free"]) <= 3 for c in junc]
                group = [c0] + [c for c, nb in zip(junc, near) if nb]
                junc = [c for c, nb in zip(junc, near) if not nb]
                J = np.rint(np.mean([c["C"][-1] for c in group], axis = 0))
                for c in group:
                    c["a1"] = J

            # ---- 6. shift onto attachment points, rasterize, sanity checks
            accepted = []
            for c in cands:
                C, a0 = c["C"], c["a0"]
                if c["kind"] == "tip":
                    # the tip stays at its interpolated position; only the base moves.
                    # (frame k's attachment point lies ~present_px behind the k-1 curve's
                    # start, so a rigid shift would pull every tip back by that much)
                    C = warp(C, a0 - C[0], np.zeros(2))
                else:
                    C = warp(C, a0 - C[0], c["a1"] - C[-1])
                chain = rasterize(C, shape)
                if snap_to_image and cur.source_image is not None and len(chain) > 2:
                    chain = snap(chain, cur.source_image)

                dC = nearest(k, chain)[0]
                away = dC > present_px
                if not away.any():
                    skipped["touches skeleton"] += 1
                    continue
                i_leave = int(np.argmax(away))
                if c["kind"] == "interior":
                    i_arrive = len(away) - 1 - int(np.argmax(away[::-1]))
                    if not away[i_leave:i_arrive + 1].all():
                        skipped["touches skeleton"] += 1
                        continue
                    a0_node = int(nearest(k, chain[:1])[1][0])
                    a1_node = int(nearest(k, chain[-1:])[1][0])
                    dist = dijkstra(cur.graph, directed = False, indices = a0_node,
                                    limit = max_detour * arclen(chain)[-1])
                    if np.isfinite(dist[a1_node]):
                        skipped["re-routed"] += 1
                        continue
                else:
                    touch = np.flatnonzero(~away[i_leave:])
                    if touch.size:
                        if c["kind"] == "junction":
                            skipped["touches skeleton"] += 1
                            continue
                        chain = chain[:max(i_leave + touch[0] - int(np.ceil(present_px)), 1)]
                        if arclen(chain)[-1] < min_gap_px:
                            skipped["too short"] += 1
                            continue
                c["chain"] = chain
                accepted.append(c)

            if not accepted:
                continue

            # ---- 7. paint the patches and rebuild the skeleton
            old = np.asarray(cur.skeleton_image).astype(bool)
            img = old.copy()
            for c in accepted:
                img[c["chain"][:, 0], c["chain"][:, 1]] = True
            for c in accepted:
                clean_join(img, c["chain"][0])
                if c["kind"] != "tip":
                    clean_join(img, c["chain"][-1])
            added = img & ~old

            new = Skeleton(img, spacing = getattr(cur, "spacing", 1), source_image = cur.source_image)
            new.path_lengths()  # skan leaves skel.distances uninitialized until this is called;
                                # path_relation_mx reads it (processSkel gets it via summarize)
            if hasattr(cur, "mask"):
                new.mask = cur.mask
            new.point_correspondence = None
            new.synthetic_pixels = ({q for q in cur.synthetic_pixels if img[q]} |
                                    {tuple(q) for q in np.argwhere(added).tolist()})
            self.seq[k] = new
            cache.pop(k, None)

            frames_patched += 1
            total_points += int(added.sum())
            for c in accepted:
                kept = c["chain"][added[c["chain"][:, 0], c["chain"][:, 1]]]
                kinds_count[c["kind"]] += 1
                self.flicker_log.append({
                    "frame": k,
                    "kind": c["kind"],
                    "return_frame": k + c["t"],       # first later frame where it is back
                    "ref_path": c["path"],            # path index in self.seq[k - 1]
                    "n_pixels": len(kept),
                    "pixels": kept,                   # (row, col) of the added pixels
                    "used_future": c["used_future"],  # False: shape from frame k-1 only
                    "snapped": bool(snap_to_image),
                })

        avg = total_points / frames_patched if frames_patched else 0.0
        print(f"repair_flicker: patched {frames_patched} of {n} frames; "
              f"{total_points} synthetic points ({avg:.1f} per patched frame).")
        if verbose:
            print(f"  patches: {kinds_count['interior']} interior, {kinds_count['tip']} tip, "
                  f"{kinds_count['junction']} junction branches")
            print("  candidate gaps not patched: " +
                  ", ".join(f"{v} {key}" for key, v in skipped.items() if v) if any(skipped.values())
                  else "  candidate gaps not patched: none")
        if frames_patched:
            print("  Point correspondences and measurements must be (re)generated after this.")


    
    def generate_skeleton_point_correspondences(self, force = False):
        '''
        attaches the relevant path_correspondence from the i to the i+1th skeleton.
        if force = False only does so when no path correspondence exists yet
        if force = True, forces it to do so even when an existing correspondence exists.
        '''
        for i in range(self.n_skel-1):
            if self.seq[i].point_correspondence is None or force == True:
                print(f"Processing frame {i}", end='\r', flush = True)
                self.seq[i].point_correspondence = correspond_all_points(self.seq[i], self.seq[i+1])
        self.seq[self.n_skel-1].point_correspondence = -1 

    
    def generate_all_measurements(self, sigma = 4):
        for i in range(self.n_skel):
            print(f"Processing frame {i}", end='\r', flush = True)
            self.seq[i].intensity_map, self.seq[i].radial_map = generate_intensity_radial_maps(self.seq[i], sigma = sigma)


    def trace_point(self, point, start = 0):
        '''
        point = point to be tracked across time, in the form (path, index)
        start = which frame to start on

        returns a 'tracker' dictionary, which is BASICALLY a list. 
        '''
        self.generate_skeleton_point_correspondences(force = False) #makes sure all correspondences are properly generated
        tracker = {}
        tracker[start] = point
        current_point = point
        for i in range(start, self.n_skel-1):
            
            #print("i = " + str(i))
            corr = self.seq[i].point_correspondence


            
            #if current_point == -1 or current_point == (-1, -1):
            if current_point not in corr:
                tracker[i+1] = (-1, -1)
            else:
                
                    #print(i, current_point, (current_point[1], current_point[0]) in corr)
                    #print(sorted(corr, key=lambda p: abs(p[0]-current_point[0]) + abs(p[1]-current_point[1]))[:5])
                tracker[i+1] = corr[current_point]
                current_point = corr[current_point]
                

            #print(tracker)
        return tracker
                
    def generate_masses(self):
        for i in range(len(self.seq)):
            self.seq[i].mass_map = generate_pt_assoc(self.seq[i])


    def trace_intensities(self):
        '''
        generate time series for intensity/radial at every point.

        stashes it in self.tracker_intensity and self.tracker_radial, which are dictionaries.
        
        '''
        
        
        skel0 = self.seq[0]
        npaths = skel0.n_paths

        self.tracker_intensity = {}
        self.tracker_radial = {}

        for p in range(npaths):
            path = range(len(skel0.path_coordinates(p)))

            for i in path:

                point = (p, i)
                tracker = self.trace_point(point, start = 0)

                intensity = []
                radial = []

                for k in range(self.n_skel):
                    trackpoint = tracker[k]
                    if trackpoint != (-1, -1): #once it is (-1, -1) it needs to stop appending; in some sense that path has terminated.
                        intensity.append(self.seq[k].intensity_map[trackpoint])
                        radial.append(self.seq[k].radial_map[trackpoint])

                # note: this interpolation should no longer be necessary, as now it's assumed that missing spaces are basically only ever intensity = 255 and radius = 0.
                # still, leaving this in as safeguard.
                self.tracker_intensity[point] = list(interpolate_nan(intensity))
                self.tracker_radial[point] = list(interpolate_nan(radial))



    def detrend_intensities(self, window = 30):
        # take in centered intensity/radial
        # return detrended



        if not hasattr(self, "centered_intensity"):
            self.center_intensities()

        detrend_intensity = {}
        detrend_radial = {}
        if window >= self.n_skel:
            print("Window size too big, automatically setting it to entire area")
        for p in self.tracker_intensity.keys():

            intensity = self.centered_intensity[p]
            radial = self.centered_radial[p]
            intensity_detrend =[]
            radial_detrend = []
            for i in range(len(intensity)):
                frames = frame_window(i, window, len(intensity))
                intensity_window = intensity[frames[0]:frames[1]]
                radial_window = radial[frames[0]:frames[1]]
                int_mean = np.mean(intensity_window)
                rad_mean = np.mean(radial_window)

                intensity_detrend.append(intensity[i] - int_mean)
                radial_detrend.append(radial[i]-rad_mean)


            detrend_intensity[p] = intensity_detrend
            detrend_radial[p] = radial_detrend

        self.detrend_intensity = detrend_intensity
        self.detrend_radial = detrend_radial
                

                
                
                

                
            

    def gaussian_smooth_intensities(self, sigma = 5):
        '''
        take tracker_intensity and radial_intensity and apply gaussian smoothing to all series, with provided sigma, and
        stash it in smooth_intensity and smooth_radial.

        '''
        if not hasattr(self, "tracker_intensity"):
            self.trace_intensities() 

        
        self.smooth_intensity = {}
        self.smooth_radial = {}

        for point in self.tracker_intensity.keys():
            self.smooth_intensity[point] =  gaussian_filter1d(self.tracker_intensity[point], sigma = sigma)
            self.smooth_radial[point] = gaussian_filter1d(self.tracker_radial[point], sigma = sigma)

        

    def center_intensities(self):
        '''
        take the gaussian-smoothed intensities and subtract the mean from them, in preparation for hilbert.
        
        store them in centered_intensity and centered_radial.
        '''
        if not hasattr(self, "smooth_intensity"):
            self.gaussian_smooth_intensities()

        self.centered_intensity = {}
        self.centered_radial = {}
        
        for point in self.smooth_intensity.keys():
            int_mean = np.mean(self.smooth_intensity[point])
            rad_mean = np.mean(self.smooth_radial[point])
            self.centered_intensity[point] =  [x - int_mean for x in self.smooth_intensity[point]]
            self.centered_radial[point] = [x - rad_mean for x in self.smooth_radial[point]]


    def hilbert_intensities(self):
        '''
        take the centered intensities and convert them into analystic singal
        that is, x + i H(x)

        function is called Hilbert but it really generates the entire analytic signal.
        '''

        if not hasattr(self, "centered_intensity"):
            self.center_intensities()

        self.hilbert_intensity = {}
        self.hilbert_intensity_amplitude = {}
        self.hilbert_intensity_angle = {}
        self.hilbert_radial = {}
        self.hilbert_radial_amplitude = {}
        self.hilbert_radial_angle = {}
        
        for point in self.centered_intensity.keys():
                self.hilbert_intensity[point] = hilbert(self.centered_intensity[point])
                self.hilbert_intensity_amplitude[point] = np.abs(self.hilbert_intensity[point])
                self.hilbert_intensity_angle[point] = np.angle(self.hilbert_intensity[point])
                
                self.hilbert_radial[point] = hilbert(self.centered_radial[point])
                self.hilbert_radial_amplitude[point] = np.abs(self.hilbert_radial[point])
                self.hilbert_radial_angle[point] = np.angle(self.hilbert_radial[point])


    def hilbert_detrend_intensities(self, window_size = 30):
        '''
        take the detrended centered intensities and convert them into analystic singal
        that is, x + i H(x)

        function is called Hilbert but it really generates the entire analytic signal.
        '''

        if not hasattr(self, "detrend_intensity"):
            
            self.detrend_intensities(window_size)

        self.hilbert_detrend_intensity = {}
        self.hilbert_detrend_intensity_amplitude = {}
        self.hilbert_detrend_intensity_angle = {}
        self.hilbert_detrend_radial = {}
        self.hilbert_detrend_radial_amplitude = {}
        self.hilbert_detrend_radial_angle = {}
        
        for point in self.detrend_intensity.keys():
                self.hilbert_detrend_intensity[point] = hilbert(self.detrend_intensity[point])
                self.hilbert_detrend_intensity_amplitude[point] = np.abs(self.hilbert_detrend_intensity[point])
                self.hilbert_detrend_intensity_angle[point] = np.angle(self.hilbert_detrend_intensity[point])
                
                self.hilbert_detrend_radial[point] = hilbert(self.detrend_radial[point])
                self.hilbert_detrend_radial_amplitude[point] = np.abs(self.hilbert_detrend_radial[point])
                self.hilbert_detrend_radial_angle[point] = np.angle(self.hilbert_detrend_radial[point])
    
    def generate_tube_elements(self, length = 10):
        # DEPRECATED - Use TubeNetwork system instead.
        splits, lengths,midpoints, starts = generate_all_splits(self.seq[0], length)
        self.seq[0].splits = splits
        self.seq[0].midpoints = midpoints


        # establish the tubes for the first skeleton.
        tube_points, tube_points_inverse, tube_midpoints = tube_element_parser(splits, midpoints)
        self.seq[0].tube_points = tube_points
        self.seq[0].tube_points_inverse = tube_points_inverse
        self.seq[0].tube_midpoints = tube_midpoints


        # track the split and midpoints over time.
        split_tracker = {}
        midpt_tracker = {}
        for p in splits:
            split_tracker[p] = self.trace_point(p)

        for m in midpoints:
            midpt_tracker[m] = self.trace_point(m)

        self.split_tracker = split_tracker
        self.midpt_tracker = midpt_tracker

        for i in range(1, self.n_skel):
            newsplit = sorted([split_tracker[p][i] for p in splits])
            newmidpoints = sorted([midpt_tracker[m][i] for m in midpoints]) # the sort _should_ be preserved, but just in case it is not...

            new_tube_points, new_tube_inverse, new_tube_midpoints = tube_element_parser(newsplit, newmidpoints)
            self.seq[i].tube_points = new_tube_points
            self.seq[i].tube_points_inverse = new_tube_inverse
            self.seq[i].tube_midpoints = new_tube_midpoints

            self.seq[i].splits = newsplit
            self.seq[i].midpoints = newmidpoints

    def aggregate_tube_masses(self):
        # DEPRECATED - Use TubeNetwork instead.
        print("Aggregating masses for each tube element...")
        if not hasattr(self.seq[0], "mass_map"):
            print("Masses not computed; computing masses.")
            self.generate_masses()

        if not hasattr(self.seq[0], "tube_points"):
            print("Tube elements not found. Generating tube elements with default length; please run generate_tube_elements if you want to change.")
            self.generate_tube_elements()
        
        for i in range(self.n_skel):
            #print(i)
            mass_map_tube = {}

            for pt in self.seq[i].splits:
                if pt != (-1, -1):
                    masses = []
    
                    tube_pts = self.seq[i].tube_points[pt]
                    for tubept in tube_pts:
                        
                        masses = masses + self.seq[i].mass_map[tubept] #append on all points owned by each tube element.
    
    
    
                    mass_map_tube[pt] = masses


                

            self.seq[i].mass_map_tube = mass_map_tube

    

    def generate_tube_network(self, tube_length):
        # NOTE: this is from newer version of code; supporting infrastructure not included in this version right now.
        raise NotImplementedError("Not available in current version.")
        ref = build_reference_skeleton(self, method = "skeleton")
        tubenet = TubeNetwork(ref, tube_length)
        tubenet.process_skelsq(self)
        tubenet.generate_adjacency_matrix()
        tubenet.generate_tube_measurements(self)
        tubenet.generate_full_tubes(self)

        self.tubenet = tubenet




def path_lengths(skel, path, end_index = None, start_index = 0):
    '''
    arc length of a skeleton path.
    '''
    coords = np.asarray(skel.path_coordinates(path), dtype = float)
    if end_index is None:
        end_index = len(coords) - 1
    segment = coords[start_index:end_index + 1]
    steps = np.linalg.norm(np.diff(segment, axis = 0), axis = 1)   # length of each step between neighbouring points
    return [0.0] + np.cumsum(steps).tolist()



def split_path_into_tubes(skel, path, tube_length):
    #takes in a path and finds the appropriate splitpoints and midpoints 

    def find_midpt(path, start, end, length): #end is inclusive
        ''' path = LENGTH coordinates of entire path
        start = start of subpath
        end = end of subpath, inclusive
        length = how long is the subpath
        '''
        
        target = length/2
        start_len = path[start]
        for i in range(start, end + 1):
            if path[i] - start_len >= target:
                if i == 0:
                    return 0
                else:
                    vals = np.abs(np.array([path[i], path[i-1]]) - start_len - target)
                    return [i, i-1][np.argmin(vals)] #this says- return the index that is CLOSER to midpt.

    
    total_length = skel.path_lengths()[path]
    exact_n = total_length/tube_length
    estimates = np.array([np.floor(exact_n), np.ceil(exact_n)])
    diff = np.abs(total_length/estimates - tube_length)

    approx_n = estimates[np.argmin(diff)]
    approx_len = total_length/approx_n
    #print(approx_n)
    #print(approx_len)
    del estimates, diff

    length_coords_preserved = np.array(path_lengths(skel, path, len(skel.path_coordinates(path))-1)) # will need this later
    
    length_coords = np.array(path_lengths(skel, path, len(skel.path_coordinates(path))-1)) #technically its not efficient to regenerate; would 
    # be smarter to replace this with a deep copy

    
    split_indices = [] #need to consider whether storing 0 in here is smart/relevant
    subpath_lengths = [] #store how long each tube element actually is
    start_indices = [0]
    for i in range(1, len(length_coords)):
        if length_coords[i] >= approx_len:
            difference = np.abs(np.array([length_coords[i-1], length_coords[i]]) - approx_len)
            choice = [i-1, i][np.argmin(difference)] #choose either i-1 or i, depending on which one is actually closer
            subpath_lengths.append(length_coords[choice])
            length_coords = length_coords - length_coords[choice]
            split_indices.append(choice)
            if choice+1 < len(length_coords): #if not, then choice is the last valid element, which means we're not appending any more after this
                start_indices.append(choice+1)

    if split_indices[-1] != len(skel.path_coordinates(path))-1:
        split_indices.append(len(skel.path_coordinates(path))-1)
        subpath_lengths.append(length_coords[-1])


            

    midpoints = [find_midpt(length_coords_preserved, 0, split_indices[0], subpath_lengths[0])]
    for i in range(1, len(split_indices)):
        midpoints.append(find_midpt(length_coords_preserved, split_indices[i-1], split_indices[i], subpath_lengths[i]))


    return split_indices, subpath_lengths, midpoints, start_indices

    

    # figure out how many tube segments we need. this will be either underestimate or overestimate, whichever gets us closer to the idealized tube_length.



def generate_all_splits(skel, tube_length):
    subtube_splits = []
    subtube_lengths = []
    subtube_midpoints = []
    subtube_starts = []
    for i in range(skel.n_paths):
        splits, lengths, midpoints, starts= split_path_into_tubes(skel, i, tube_length)
        starts_tagged = [(i, s) for s in starts]
        splits_tagged = [(i, s) for s in splits]
        lengths_tagged = [(i, l) for l in lengths]
        midpoints_tagged = [(i, m) for m in midpoints]
        
        subtube_splits = subtube_splits + splits_tagged
        #subtube_lengths = subtube_lengths + lengths_tagged
        subtube_midpoints = subtube_midpoints + midpoints_tagged

        subtube_starts = subtube_starts + starts_tagged
        ###subtube_splits.append(splits)
        subtube_lengths.append(lengths)
        ###subtube_midpoints.append(midpoints)
    return subtube_splits, subtube_lengths, subtube_midpoints, subtube_starts


def tube_element_parser(splits, midpoints):
    n_paths = max([pt[0] for pt in splits]) + 1 # figure out how many paths there are
    tube_points = {} #tube_points[pt] where pt is a element of splits, tracks all points belonging in a tube element.
    tube_points_inverse = {} #basically the 'inverse' of tube_points; tube_points_inverse[pt] finds the (split point of) the tube element that pt is in.
    tube_midpoints = {}
    for i in range(len(splits)):
        tube_midpoints[splits[i]] = midpoints[i]
        
    for p in range(n_paths):
        pts = sorted(set(x for x in splits if x[0] == p)) #filter out the relevant points
        vals = [pt[1] for pt in pts] #get the actual relevant index, since all of them will have identical 0 index
        for i in range(len(pts)):
            pt = vals[i]
            if i == 0:
                tube_points[pts[i]] = [(p, k) for k in range(pt+1)]
                for k in range(pt+1):
                    tube_points_inverse[(p, k)] = pts[i]
            else:
                prevpt = vals[i-1]
                tube_points[pts[i]] = [(p, k) for k in range(prevpt+1, pt+1)]
                for k in range(prevpt+1, pt+1):
                    tube_points_inverse[(p, k)] = pts[i]


    return tube_points, tube_points_inverse, tube_midpoints



def visualize_synthetic_pixels(skelseq, patched_only=False, figsize=(9, 8), markersize=4):
    """Step through a SkelSeq: skeleton in gray, repair_flicker's synthetic pixels in red.

    patched_only=True steps through only the frames that were patched.
    Toolbar zoom/pan is kept when changing frames. Needs %matplotlib widget.
    """
    frames = [f for f, s in enumerate(skelseq.seq)
              if not patched_only or getattr(s, "synthetic_pixels", None)]
    if not frames:
        raise ValueError("No patched frames; run repair_flicker first.")
    log = getattr(skelseq, "flicker_log", [])

    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(bottom=0.12)
    lines = LineCollection([], colors="0.5", linewidths=1)
    ax.add_collection(lines)
    dots, = ax.plot([], [], "o", color="red", markersize=markersize, linestyle="none")
    height, width = skelseq.seq[frames[0]].skeleton_image.shape[:2]
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)
    ax.set_aspect("equal")

    slider = Slider(fig.add_axes([0.15, 0.03, 0.7, 0.03]),
                    "Patched #" if patched_only else "Frame",
                    0, max(len(frames) - 1, 1), valinit=0, valstep=1)

    def update(_=None):
        f = frames[min(int(slider.val), len(frames) - 1)]
        skel = skelseq.seq[f]
        lines.set_segments([skel.path_coordinates(p)[:, ::-1] for p in range(skel.n_paths)])
        syn = np.array(sorted(getattr(skel, "synthetic_pixels", set()))).reshape(-1, 2)
        dots.set_data(syn[:, 1], syn[:, 0])
        kinds = [e["kind"] for e in log if e["frame"] == f]
        ax.set_title(f"Frame {f}: {len(syn)} synthetic pixels"
                     + (f" ({', '.join(kinds)})" if kinds else ""))
        fig.canvas.draw_idle()

    slider.on_changed(update)
    update()
    fig._synthetic_slider = slider  # keep the widget alive
    plt.show()
    return fig, ax, slider






def measurement_heatmap(skelsq, measurement = "radial", data_dict = None):
    '''
    note: this one has a llm coded fix for last minute minor error
    '''
    if data_dict is None:
        if measurement == "radial":
            data_dict = skelsq.tracker_radial
        elif measurement == "intensity":
            data_dict = skelsq.tracker_intensity
        else:
            raise ValueError("measurement must be 'radial' or 'intensity'")

    skel0 = skelsq.seq[0]
    points = [(p, i) for p in range(skel0.n_paths) for i in range(len(skel0.path(p)))]

    heatmap = np.full((len(points), skelsq.n_skel), np.nan)
    for row, point in enumerate(points):
        values = np.asarray(data_dict[point], dtype = float)
        heatmap[row, :len(values)] = values   # copies; data_dict is not modified
    return heatmap


def frequency_heatmap(skelsq, measurement = "radial", window = 40, h = 3):
    '''
    note: this one has a LLM fix inside to handle a last minute error

    h is how many seconds each frame represents. Defaults to 3 seconds between frames,
    '''
    if measurement == "intensity":
        angles = skelsq.hilbert_detrend_intensity_angle
    elif measurement == "radial":
        angles = skelsq.hilbert_detrend_radial_angle
    else:
        raise ValueError("measurement must be 'radial' or 'intensity'")

    skel0 = skelsq.seq[0]
    points = [(p, i) for p in range(skel0.n_paths) for i in range(len(skel0.path(p)))]

    freq_map = np.full((len(points), skelsq.n_skel), np.nan)
    freq_map_avg = np.full((len(points), skelsq.n_skel), np.nan)
    for row, point in enumerate(points):
        phase = angles[point]
        if len(phase) < 2:
            continue   # compute_frequency needs at least two frames
        freq = compute_frequency(phase, h = h)
        freq_map[row, :len(freq)] = freq
        freq_map_avg[row, :len(freq)] = moving_avg_data(freq, window)
    return freq_map, freq_map_avg
            
            


def moving_avg_data(data, window = 30):


    data_avg = []

    for i in range(len(data)):
        frames = frame_window(i, window, len(data))
        data_window = data[frames[0]:frames[1]]
        mean = np.mean(data_window)

        data_avg.append(mean)


    return data_avg
                
def compute_frequency(arr, h = 3):
    #h = # of seconds per frame
    arr = np.unwrap(arr)
    freq_arr = []

    for i in range(len(arr)):
        if i == 0: #do forward difference
            derivative = (arr[i + 1] - arr[i])/h
        elif i == (len(arr) - 1): #backward difference
            derivative = (arr[i] - arr[i-1])/h
        else:
            derivative = (arr[i+1] - arr[i-1])/(2*h)

        freq = derivative/(2*np.pi)
        freq_arr.append(freq)
    return freq_arr




        
def frame_window(i, size, seq_length):


    win = min(size, seq_length)
    start = i - size // 2
    if start < 0:
        start = 0
    if start > seq_length - win:
        start = seq_length - win

    return (start, start + win)




def thresholdFrame(img, method = 'isodata'):
    # inputs:
    # img: a grayscale image, which should be a N x M array containing np.uint8 values from 0 to 255
    # method: which thresholding method to use. 
    # 
    # output: a binarized image (i.e all black/white) which is compatiable with cv2 (i.e has uint8 values 0, 255)
    
    #scikit handles the actual thresholding
    # this function mostly ensures the output is converted into a form that cv2 will accept
    match method:
        case 'isodata':
            thresh = threshold_isodata(img) 
        case 'otsu':
            thresh = threshold_otsu(img)
        case 'sauvola':
            thresh = threshold_sauvola(img) #currently using default parameters window_size = 15
        case 'niblack':
            thresh = threshold_niblack(img) #currently using default parameters window_size = 15, k = 0.8
        case _:
            raise ValueError("Invalid method provided: provide one of isodata, otsu, sauvola, niblack")
    binary = img > thresh
    img = binary.astype(np.uint8) * 255
    return img



# =============================================================================
# Drift-corrected Fréchet matching
# Needs numpy as np and tslearn's frechet_path, both already imported there.
# 
# LLM CODE: a patch for the default frechet_path to fix the bias in it's tiebreaking.
    # still needs some review, but seems to fix a substantial amount of drift.
# =============================================================================

def _arc_length(path):
    '''Distance along a path at each of its points, starting at 0.'''
    path = np.asarray(path, dtype = float)
    if len(path) < 2:
        return np.zeros(len(path))
    steps = np.linalg.norm(np.diff(path, axis = 0), axis = 1)
    return np.concatenate([[0.0], np.cumsum(steps)])


def _resample_path(path, step = 1.0):
    '''
    Resample a path at even spacing along its length.

    Returns the resampled points and the distance along the original path of
    each one. Skeleton pixels are 1 px apart on straight steps but 1.41 px on
    diagonal ones; matching evenly spaced points stops that unevenness from
    biasing the match.
    '''
    path = np.asarray(path, dtype = float)
    s = _arc_length(path)
    n = max(int(round(s[-1] / step)) + 1, 2)
    t = np.linspace(0, s[-1], n)
    points = np.column_stack([np.interp(t, s, path[:, d]) for d in range(path.shape[1])])
    return points, t


def _frechet_targets(path1, path2, max_slope, step):
    '''
    One-directional Fréchet match on resampled paths.

    Returns, for every point of path1, the distance along path2 of the point
    it is matched to. Where one resampled point matches several, the middle
    match is used.
    '''
    r1, t1 = _resample_path(path1, step)
    r2, t2 = _resample_path(path2, step)
    pairs, _ = frechet_path(r1, r2, be = "numpy", global_constraint = "itakura",
                            itakura_max_slope = max_slope)
    runs = {}
    for a, b in pairs:
        runs.setdefault(a, []).append(b)
    matched = np.array([t2[runs[a][len(runs[a]) // 2]] for a in range(len(r1))])
    return np.interp(_arc_length(path1), t1, matched)


def _nearest_index(sorted_values, targets):
    '''Index of the nearest entry of an increasing array, for each target.'''
    if len(sorted_values) == 1:
        return np.zeros(len(targets), dtype = int)
    idx = np.clip(np.searchsorted(sorted_values, targets), 1, len(sorted_values) - 1)
    closer_left = (targets - sorted_values[idx - 1]) <= (sorted_values[idx] - targets)
    return idx - closer_left


def frechet_pairs(path1, path2, max_slope = 8.0, step = 1.0):
    '''
    Match every point of path1 to one point of path2, with less systematic drift
    than a plain frechet_path call.

    A discrete Fréchet match only fixes its worst-matched pair; elsewhere many
    matches tie, and tslearn always breaks ties the same way, so points slide
    along tubes over many frames. This version:
      - matches evenly resampled copies of the paths (see _resample_path), and
      - matches both forwards and with both paths reversed, then averages where
        each point lands, so the tie-breaking pushes cancel out.

    path1, path2: (n, 2) arrays of (row, col), already running in the same
        direction and with any frame-to-frame shift removed.
    max_slope: tslearn's itakura_max_slope. If the constraint is infeasible,
        frechet_path's RuntimeWarning passes through unchanged, so the retry
        loop in correspondence_func still works.
    step: resampling spacing in px.

    Returns a list of (i, j) pixel-index pairs, one for every point i of path1,
    in the same form as frechet_path(...)[0].
    '''
    path1 = np.asarray(path1, dtype = float)
    path2 = np.asarray(path2, dtype = float)
    s2 = _arc_length(path2)

    forward = _frechet_targets(path1, path2, max_slope, step)
    # reversed run: distances come back measured from path2's far end, and in
    # reversed point order; convert both back
    backward = s2[-1] - _frechet_targets(path1[::-1], path2[::-1], max_slope, step)[::-1]

    j = _nearest_index(s2, 0.5 * (forward + backward))
    return [(i, int(jj)) for i, jj in enumerate(j)]