import numpy as np
import os
import re
import pydicom
import math
import h5py

from .patch_extraction import (
    PATCH_POINT_INDICES, TARGET_PATCH_SIZE, PATCH_AREA_PX, process_xray,
    create_patches_for_knee, parse_paths,
)


VISIT = "V00"
# Column names (automatically constructed based on visit)
KL_GRADE_COLUMN = f"{VISIT}XRKL"
JSNM_COLUMN     = f"{VISIT}XRJSM"
JSNL_COLUMN     = f"{VISIT}XRJSL"
OSFM_COLUMN     = f"{VISIT}XROSFM"
OSTM_COLUMN     = f"{VISIT}XROSTM"
OSTL_COLUMN     = f"{VISIT}XROSTL"
OSFL_COLUMN     = f"{VISIT}XROSFL"
EXPECTED_LANDMARKS_PER_KNEE = 74
TOTAL_LANDMARKS = EXPECTED_LANDMARKS_PER_KNEE * 2


def get_values_by_id(txt_file, search_id, column_name):
    """
    Retrieve two values for SIDE=1 (right) and SIDE=2 (left) where READPRJ=15 for a given ID.
    If READPRJ=15 is not found, fallback to READPRJ=37 or READPRJ=42.

    Parameters:
    - txt_file: numpy array containing the text data.
    - search_id: str, the ID to search for (first column).
    - column_name: str, the name of the column to retrieve value from.

    Returns:
    - Tuple (value_for_SIDE_1, value_for_SIDE_2) or -1 if not found.
    """
    # Extract header row (first row)
    headers = txt_file[0]

    # Find column indices
    # Convert headers to uppercase for case-insensitive checking
    headers_upper = [header.upper() for header in headers] # some headers are in lowercases
    if column_name not in headers_upper:
        print(f"Column '{column_name}' not found!")
        return None, None


    col_index = np.where(np.char.upper(headers) == column_name)[0][0]  # Target column
    side_index = np.where(headers == "SIDE")[0][0]  # 'SIDE' column index
    readprj_index = np.where(np.char.upper(headers) == "READPRJ")[0][0]  # 'READPRJ' column index; some will be in lowercase

    # Try priority READPRJ values in order: 15 → 37 → 42
    readprj_priority = ["15", "37", "42"]

    value_1, value_2 = None, None  # Variables to store values

    for readprj in readprj_priority:
        for row in txt_file[1:]:  # Skip header row
            if row[0] == search_id and row[readprj_index] == readprj:  # Match ID and READPRJ
                if row[side_index] == "1":
                    value_1 = row[col_index]
                elif row[side_index] == "2":
                    value_2 = row[col_index]

        # If both SIDE=1 and SIDE=2 are found, stop searching
        if value_1 is not None and value_2 is not None:
            if readprj != "15":
                print(f"Using READPRJ={readprj} for ID {search_id} because READPRJ=15 is missing.")
            break

    # Handle empty strings and convert to int safely
    # def safe_int(value):
    #     return int(value) if value and value.strip() != '' else None

    def safe_int(value):
        if value is None or str(value).strip() == "":
            return None
        try:
            # Try integer first
            return int(value)
        except ValueError:
            try:
                # If not an integer, try float then round
                return round(float(value))
            except ValueError:
                return None

    value_1 = safe_int(value_1)
    value_2 = safe_int(value_2)

    # If any value is still missing, print a warning
    if value_1 is None:
        print(f"Data missing for ID {search_id}: SIDE=1 not found in READPRJ=15, 37, or 42!")
        value_1 = -999
    if value_2 is None:
        print(f"Data missing for ID {search_id}: SIDE=2 not found in READPRJ=15, 37, or 42!")
        value_2 = -999

    return value_1, value_2


# --- Function to Read .pts File ---
def read_pts_file(filepath, expected_points):
    """Reads landmark points from a .pts file."""
    points = []
    try:
        with open(filepath, 'r') as f:
            lines = f.readlines()

        # Find lines between { and }
        start_index = -1
        end_index = -1
        for i, line in enumerate(lines):
            if line.strip() == '{':
                start_index = i + 1
            elif line.strip() == '}':
                end_index = i
                break

        if start_index == -1 or end_index == -1 or start_index >= end_index:
             print(f"Warning: Could not find valid {{ ... }} block in {filepath}")
             return None

        point_lines = lines[start_index:end_index]

        for line in point_lines:
            line = line.strip()
            if not line: # Skip empty lines
                continue
            try:
                # Use regex to find floating point numbers, robust to extra spaces
                coords = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", line)
                if len(coords) == 2:
                    points.append([float(coords[0]), float(coords[1])])
                else:
                    print(f"Warning: Skipping malformed line in {filepath}: '{line}'")
            except ValueError:
                print(f"Warning: Could not parse line in {filepath}: '{line}'")
                continue # Skip lines that can't be parsed

        if len(points) != expected_points:
            print(f"Warning: Expected {expected_points} points, but found {len(points)} in {filepath}")
            # Decide how to handle this: return None, return partial data, raise error?
            # Returning None is safer if exact number is critical.
            return None

        return np.array(points) # Shape: (expected_points, 2)

    except FileNotFoundError:
        print(f"Error: PTS file not found: {filepath}")
        return None
    except Exception as e:
        print(f"Error reading PTS file {filepath}: {e}")
        return None

# --- Main Processing Logic ---
def main():
    # Only V00 DICOM stems are eligible.
    patient_ids = sorted(os.path.splitext(f)[0] for f in os.listdir(IMAGE_DIR)
                         if f.endswith(".dcm") and f[:-4].isdigit())
    if not patient_ids:
        raise ValueError("No OAI DICOM files")
    txt_data = np.loadtxt(TXT_FILE_PATH, dtype=str, delimiter="|", ndmin=2)

    # 3. Process each patient
    all_patient_features_L = []
    all_patient_features_R = []
    kl_grades_L_list = []
    kl_grades_R_list = []
    processed_ids = []  # To keep track of successfully processed patient IDs

    # Define the auxiliary metric columns you want to extract
    auxiliary_columns = [
        JSNM_COLUMN,
        JSNL_COLUMN,
        OSFM_COLUMN,
        OSTM_COLUMN,
        OSTL_COLUMN,
        OSFL_COLUMN,
    ]

    # Create storage dicts for auxiliary features, separate for left and right knees
    all_patient_aux_features_L = []
    all_patient_aux_features_R = []


    # Assuming txt_data is your DataFrame or dictionary with metric values per patient

    if txt_data is not None and len(patient_ids) > 0:
        for patient_id in patient_ids:
            aux_features_L  = []
            aux_features_R = []
            print(f"\nProcessing patient ID: {patient_id}")

            pts_filepath = os.path.join(PTS_DIR, f"{patient_id}.pts")
            landmarks = read_pts_file(pts_filepath, TOTAL_LANDMARKS)

            if landmarks is None:
                print(f"Skipping patient {patient_id} due to issues reading landmarks.")
                continue

            # Extract KL grades for right and left knees
            kl_right, kl_left = get_values_by_id(txt_data, patient_id, KL_GRADE_COLUMN)

            # Extract auxiliary metric values (right and left) for each column
            for col in auxiliary_columns:

                val_right, val_left = get_values_by_id(txt_data, patient_id, col)
                aux_features_R.append(val_right)
                aux_features_L.append(val_left)

            print(f"Auxiliary features for {patient_id}: Right={aux_features_R}, Left={aux_features_L}")


            # Flatten landmarks as before
            landmarks_flat = landmarks.flatten()

            # Extract features for left knee landmarks
            feature_vector_L = landmarks_flat[:EXPECTED_LANDMARKS_PER_KNEE*2]
            all_patient_features_L.append(feature_vector_L)
            kl_grades_L_list.append(kl_left)
            all_patient_aux_features_L.append(aux_features_L)

            # Extract features for right knee landmarks
            feature_vector_R = landmarks_flat[EXPECTED_LANDMARKS_PER_KNEE*2:TOTAL_LANDMARKS*2]
            all_patient_features_R.append(feature_vector_R)
            kl_grades_R_list.append(kl_right)
            all_patient_aux_features_R.append(aux_features_R)

            processed_ids.append(patient_id)
            print(f"Successfully processed patient {patient_id}. Feature vector shapes: {feature_vector_L.shape}, {feature_vector_R.shape}")

    print(f"\nCollected features for {len(processed_ids)} patients.")

    all_features_L_np = np.array(all_patient_features_L)
    print(f"Final left knee feature matrix shape: {all_features_L_np.shape}") # (num_patients*2, 150)
    all_features_R_np = np.array(all_patient_features_R)
    print(f"Final right knee feature matrix shape: {all_features_R_np.shape}") # (num_patients*2, 150)

    # Store KL grades separately for convenience in plotting/analysis
    kl_grades_L_np = np.array(kl_grades_L_list) # Shape: (num_patients*2, 1)
    kl_grades_R_np = np.array(kl_grades_R_list) # Shape: (num_patients*2, 1)

    aux_L_np = np.array(all_patient_aux_features_L) # Shape: (num_patients, num_aux_features)
    aux_R_np = np.array(all_patient_aux_features_R) # Shape: (num_patients, num_aux_features)

    shapes_L_2d = transformTo2d(all_features_L_np)
    shapes_R_2d = transformTo2d(all_features_R_np)
    if not processed_ids:
        raise ValueError("No valid OAI patients")
    np.savez(SHAPELR_NPZ, id=processed_ids, shapes_L=shapes_L_2d, shapes_R=shapes_R_2d, KL_L=kl_grades_L_np, KL_R=kl_grades_R_np, aux_L_np=aux_L_np, aux_R_np=aux_R_np)

    return {
        "id": processed_ids,
        "shapes_L": shapes_L_2d,
        "shapes_R": shapes_R_2d,
        "KL_L": kl_grades_L_np,
        "KL_R": kl_grades_R_np,
        "aux_L_np": aux_L_np,
        "aux_R_np": aux_R_np
    }


def transformTo2d(data):
    '''
    Transform 1d landmarks [x1, y1, x2, y2, ...] into
    [(x1, y1),
     (x2, y2),
       ...   ]
    '''
    if len(data.shape) == 1:
        landmarks = data[:EXPECTED_LANDMARKS_PER_KNEE*2]
        return np.vstack((landmarks[::2], landmarks[1::2])).T

    res = []
    for d in data:
        landmarks = d[:EXPECTED_LANDMARKS_PER_KNEE*2]
        res.append(np.vstack((landmarks[::2], landmarks[1::2])).T)
    return np.array(res)

def save_knee_to_hdf5(hf, patient_id, knee_side, processed_image, shapes, kl_grade,
                      patch_half_width, aux_features, target_size, point_indices, flip=False):
    """
    Extracts patches and saves to HDF5 under patient_id_knee_side group.
    """
    if kl_grade == -999:
        return

    patches, successful_indices = create_patches_for_knee(
        processed_image, shapes, point_indices,
        patch_half_width, target_size, horizontally_flip=flip
    )

    if patches:
        patches_np = np.expand_dims(np.array(patches, dtype=np.float32), axis=-1)
    else:
        patches_np = np.zeros((0, target_size[0], target_size[1], 1), dtype=np.float32)

    group_name = f"{patient_id}_{knee_side}"
    grp = hf.create_group(group_name)
    grp.create_dataset('patches', data=patches_np, compression="gzip")
    grp.create_dataset('kl_grade', data=np.array([kl_grade], dtype=np.int32))
    grp.create_dataset('aux_feature', data=np.array([aux_features], dtype=np.int32))
    grp.create_dataset('patch_source_point_indices', data=np.array(successful_indices, dtype=np.int32))

    # --- Metadata ---
    grp.attrs['side'] = knee_side
    grp.attrs['is_flipped'] = bool(flip)
    grp.attrs['target_patch_size'] = target_size
    grp.attrs['original_num_points'] = len(shapes)
    grp.attrs['requested_point_indices'] = point_indices.tolist()
    grp.attrs['patch_half_width'] = patch_half_width

    print(f"    Stored {patches_np.shape[0]} patches for {group_name} (KL {kl_grade}) with aux features {aux_features}.")


if __name__ == "__main__":
    args = parse_paths()
    IMAGE_DIR = BASE_DICOM_PATH = args.images
    PTS_DIR = args.points
    TXT_FILE_PATH = args.labels
    SHAPELR_NPZ = args.out / "id_shapes_LR_V00.npz"
    OUTPUT_HDF5_PATIENT_GROUPED_FILE = args.out / "V00_knee_patches_patient_grouped_16_100_all_feature.h5"
    if SHAPELR_NPZ.exists() or OUTPUT_HDF5_PATIENT_GROUPED_FILE.exists():
        raise FileExistsError("Choose a fresh output directory")
    data = main()
    patient_ids = data["id"]
    shapes_L_2d = data["shapes_L"]
    shapes_R_2d = data["shapes_R"]
    kl_grades_L_np = data["KL_L"]
    kl_grades_R_np = data["KL_R"]
    aux_features_L = data["aux_L_np"]
    aux_features_R = data["aux_R_np"]
    print(f"Processing {len(patient_ids)} patients for grouped HDF5...")
    print(len(shapes_L_2d), len(shapes_R_2d), len(kl_grades_L_np), len(kl_grades_R_np))

    # === MAIN LOOP ===
    with h5py.File(OUTPUT_HDF5_PATIENT_GROUPED_FILE, 'w') as hf:
        # Store global info
        dt = h5py.string_dtype(encoding='utf-8')
        hf.create_dataset('patient_ids_order', data=np.array(patient_ids, dtype=dt))
        hf.create_dataset('global_patch_point_indices_definition', data=PATCH_POINT_INDICES)

        for patient_idx, patient_id_str in enumerate(patient_ids):
            print(f"  Processing patient {patient_idx + 1}/{len(patient_ids)}: {patient_id_str}")

            # --- Load DICOM ---
            file_path = os.path.join(BASE_DICOM_PATH, f"{patient_id_str}.dcm")
            try:
                dicom_data = pydicom.dcmread(file_path)
                image_raw = dicom_data.pixel_array.astype(np.float64)
            except FileNotFoundError:
                print(f"    ERROR: DICOM file not found for {patient_id_str} at {file_path}. Skipping.")
                continue
            except Exception as e:
                print(f"    ERROR: Could not read or process DICOM for {patient_id_str}: {e}. Skipping.")
                continue

            processed_image = process_xray(image_raw, 5, 99, 65535)
            img_h, img_w = image_raw.shape

            # Patch half-width calculation
            patch_half_width = math.sqrt(PATCH_AREA_PX / (3560 * 4320)) * math.sqrt(img_h * img_w) / 2
            # patch_half_width = (np.sqrt(128*128) / np.sqrt(3560*4320)) * np.sqrt(img_h*img_w) / 2

            # Get this patient's shape & KL data
            shapes_L = shapes_L_2d[patient_idx]
            shapes_R = shapes_R_2d[patient_idx]
            kl_L = kl_grades_L_np[patient_idx]
            kl_R = kl_grades_R_np[patient_idx]
            aux_L = aux_features_L[patient_idx]
            aux_R = aux_features_R[patient_idx]

            # --- Save both knees ---
            save_knee_to_hdf5(hf, patient_id_str, "L", processed_image, shapes_L, kl_L,
                            patch_half_width, aux_L, TARGET_PATCH_SIZE, PATCH_POINT_INDICES, flip=True)

            save_knee_to_hdf5(hf, patient_id_str, "R", processed_image, shapes_R, kl_R,
                            patch_half_width, aux_R, TARGET_PATCH_SIZE, PATCH_POINT_INDICES, flip=False)
