"""[nds_get_data]

    utilies for nsd
"""
import numpy as np
import nibabel as nb
from scipy.stats import zscore
from nsd_access import NSDAccess
import os


def get_conditions(nsd_dir, sub, n_sessions):
    """conditions = get_conditions(nsd_dir, sub, n_sessions)

    Arguments:
    __________

        nsd_dir (os.path): absolute path to the NSD data folder.

        sub (string): subject identifier (e.g. subj01)

        n_sessions (int): the number of sessions to fetch data from

    Returns:
    __________

        [type]: [description]
    """

    # initiate nsda
    nsda = NSDAccess(nsd_dir)

    # read behaviour files for current subj
    conditions = []

    # loop over sessions
    for ses in range(n_sessions):
        ses_i = ses+1
        print(f'\t\tsub: {sub} fetching condition trials in session: {ses_i}')

        # we only want to keep the shared_1000
        this_ses = np.asarray(
            nsda.read_behavior(subject=sub, session_index=ses_i)['73KID'])

        # these are the 73K ids.
        valid_trials = [j for j, x in enumerate(this_ses)]

        # this skips if say session 39 doesn't exist for subject x
        # (see n_sessions comment above)
        if valid_trials:
            conditions.append(this_ses)

    return conditions


def get_betas(nsd_dir, sub, n_sessions, mask=None, targetspace='func1pt8mm'):
    """ betas = get_betas(nsd_dir, sub, n_sessions, mask, targatspace)

    Arguments:
    ___________

        nsd_dir (os.path): absolute path to the NSD data folder.

        sub (string): subject identifier (e.g. subj01)

        n_sessions (int): the number of sessions to fetch data from

        mask (bool or index, optional): logical mask (e.g. a specific roi)

        targetspace (str, optional): Data preparation space.
            Defaults to 'func1pt8mm'.

    Returns:
    __________

        array: numpy array of betas with shape features x conditioons
    """

    # initiate nsda
    nsda = NSDAccess(nsd_dir)

    data_folder = os.path.join(
        nsda.nsddata_betas_folder,
        sub,
        targetspace,
        'betas_fithrf_GLMdenoise_RR')

    betas = []
    # loop over sessions
    # trial_index=0
    
    # Define conaxis here to ensure it's always available
    conaxis = 1 # Assuming axis=1 is the correct axis for z-scoring across voxels/vertices

    for ses in range(n_sessions):
        ses_i = ses+1
        si_str = str(ses_i).zfill(2)

        # sess_slice = slice(trial_index, trial_index+750)
        print(f'\t\tsub: {sub} fetching betas for trials in session: {ses_i}')

        # we only want to keep the shared_1000
        this_ses = nsda.read_behavior(subject=sub, session_index=ses_i)

        # these are the 73K ids.
        ses_conditions = np.asarray(this_ses['73KID'])

        valid_trials = [j for j, x in enumerate(ses_conditions)]
        # Inside get_betas, after valid_trials definition
        print(f"DEBUG: Session {ses_i}, valid_trials count: {len(valid_trials)}")
        # this skips if say session 39 doesn't exist for subject x
        # (see n_sessions comment above)
        if valid_trials:

            if targetspace == 'fsaverage':
                # conaxis = 1 # Moved to top of function

                # load lh
                img_lh = nb.load(
                        os.path.join(
                            data_folder,
                            f'lh.betas_session{si_str}.mgz'
                            )
                        ).get_data().squeeze()

                # load rh
                img_rh = nb.load(
                        os.path.join(
                            data_folder,
                            f'rh.betas_session{si_str}.mgz'
                            )
                        ).get_data().squeeze()

                # concatenate
                all_verts = np.vstack((img_lh, img_rh))

                # mask
                if mask is not None:
                    tmp = zscore(all_verts, axis=conaxis).astype(np.float32)

                    # you may want to get several ROIs from a list of ROIs at
                    # once
                    if type(mask) == list:
                        masked_betas = []
                        for mask_is in mask:
                            tmp2 = tmp[mask_is, :]
                            # check for nans
                            # good = np.any(np.isfinite(tmp2), axis=1)
                            masked_betas.append(tmp2)
                        betas.append(masked_betas) # Append list of masked betas
                    else: # Assuming mask is a single boolean mask or indices
                        tmp2 = tmp[mask, :] # Corrected: use 'mask' not 'mask_is'
                        masked_betas = tmp2
                        betas.append(masked_betas) # Append the masked betas
                else:
                    betas.append(
                        (zscore(
                            all_verts,
                            axis=conaxis)).astype(np.float32) # Keep as float32
                        )
            else: # targetspace is 'func1pt8mm'
                # conaxis = 1 # Moved to top of function
                
                # Get all trial indices for the current session
                # Assuming 750 trials per session as is common in NSD behavior files
                all_trial_indices_this_session = np.arange(len(ses_conditions)) 

                # Use ROI-specific loading when mask is provided
                if mask is not None:
                    img = nsda.read_betas(
                        sub,
                        si_str,
                        trial_index=all_trial_indices_this_session, # Pass all trial indices
                        data_type='betas_fithrf_GLMdenoise_RR',
                        data_format='func1pt8mm',
                        mask=mask  # Pass mask for efficient loading
                    )
                else:
                    img = nsda.read_betas(
                        sub,
                        si_str,
                        trial_index=all_trial_indices_this_session, # Pass all trial indices
                        data_type='betas_fithrf_GLMdenoise_RR',
                        data_format='func1pt8mm'
                    )
                
                # Ensure you get the actual data array from the Nibabel object if it is one
                if hasattr(img, 'get_fdata'): # More robust way to get data from Nibabel object
                    img_data = img.get_fdata()
                else: # Assume it's already a numpy array
                    img_data = img
                    
                img_data = np.nan_to_num(img_data) # Handle NaNs
                
                print(f"DEBUG: Raw img_data shape: {img_data.shape}")
                print(f"DEBUG: Raw img_data unique values (first 5): {np.unique(img_data)[:5]}")
                print(f"DEBUG: Raw img_data mean: {np.mean(img_data)}")
                print(f"DEBUG: Raw img_data std: {np.std(img_data)}")

                if mask is not None:
                    # If mask was passed to nsda.read_betas(), the data is already masked
                    # and comes in format (n_trials, n_masked_voxels)
                    print(f"DEBUG: Masked img_data shape: {img_data.shape}")
                    # The data is already masked, so we can directly z-score and append
                    # img_data should be (n_trials, n_masked_voxels)
                    zscored_masked_betas = zscore(img_data, axis=conaxis).astype(np.float32)
                    betas.append(zscored_masked_betas)
                else:
                    # If no mask, z-score the full flattened data
                    # Assuming img_data is (X, Y, Z, N_trials)
                    # Transpose to (N_trials, X, Y, Z) then reshape to (N_trials, X*Y*Z)
                    full_session_betas_flat = img_data.transpose(3,0,1,2).reshape(img_data.shape[-1], -1)
                    zscored_full_betas = zscore(full_session_betas_flat, axis=conaxis)
                    betas.append(zscored_full_betas.astype(np.float32)) # Keep as float32
    
    # At the very end of get_betas, before `return betas`
    print(f"DEBUG: Final betas list length: {len(betas)}")
    if len(betas) > 0:
        # Concatenate the list of arrays if you want a single array
        # Assuming axis=0 for trials/timepoints, so we stack along the trial dimension.
        # Each element in 'betas' list should be (N_trials_in_session, N_voxels_in_mask) or (N_trials_in_session, N_total_voxels_flat)
        final_betas_array = np.concatenate(betas, axis=0) 
        print(f"DEBUG: Concatenated betas array shape: {final_betas_array.shape}")
        return final_betas_array 
    else:
        print("DEBUG: Betas list is empty. Returning empty array.")
        return np.array([0.]) # Return a single zero if no data was loaded


def get_labels(sub, betas_dir, nsd_dir, condition_list):
    """labels = get_labels(sub, betas_dir, nsd_dir, condition_list)

    Arguments:
    __________

        sub (str): NSD subject identifier (e.g. subj01)

        betas_dir (os.path): absolute path where the betas are saved

        nsd_dir (os.path): absolute path where the NSD data lives

        condition_list (int or list): lits of nsd conditions

    Returns:
    __________

        [array]: one hot like vector of categories.
    """

    nsda = NSDAccess(nsd_dir)

    # get the categories
    labels = np.load(os.path.join(
        betas_dir, 'all_stims_category_labels.npy'
    ), allow_pickle=True)

    label_file = os.path.join(betas_dir, f'{sub}_sample_labels.npy')

    if not os.path.exists(label_file):
        print('computing category labels')
        # convert category names to binary vectors
        # scrape all available text labels:
        flat_labels = [item for sublist in labels for item in sublist]
        all_labels = sorted(list(set(flat_labels)))
        num_labels = len(all_labels)

        # index to text label
        labels_to_indices = {all_labels[i]: i for i in range(len(all_labels))}
        # text label to index

        # get the specific labels for the condition list and binarise
        categories = nsda.read_image_coco_category(
            condition_list
        )

        bin_vectors = []
        for category in categories:
            bin_vector = np.zeros(num_labels)
            idx_vector = [labels_to_indices[x] for x in category]
            bin_vector[idx_vector] = 1
            bin_vectors.append(bin_vector)

        label_matrix = np.asarray(bin_vectors)

        print(f'saving serialised label matrix to:\n\t {label_file}')
        np.save(label_file, label_matrix)

    else:
        print(f'loading serialised label matrix from:\n\t {label_file}')
        label_matrix = np.load(label_file, allow_pickle=True)

    return label_matrix
