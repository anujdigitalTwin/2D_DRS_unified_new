import os
import cv2
import pandas as pd


def annotate_image(image_path: str, df: pd.DataFrame) -> str:
    """
    Annotates an image using cx, cy coordinates from a DataFrame.

    Parameters:
        image_path (str): Relative path to input image.
        df (pd.DataFrame): DataFrame with columns ['frame', 'cx', 'cy', 'method'].

    Returns:
        str: Relative path to the annotated image.
    """

    # Validate dataframe structure
    required_columns = {'frame', 'cx', 'cy', 'method'}
    if not required_columns.issubset(df.columns):
        raise ValueError(f"DataFrame must contain columns: {required_columns}")

    # Read image
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at path: {image_path}")

    # Plot all rows
    for _, row in df.iterrows():
        cx = int(row['cx'])
        cy = int(row['cy'])
        frame = row['frame']
        method = str(row['method'])

        # Draw point
        cv2.circle(image, (cx, cy), radius=6, color=(0, 0, 255), thickness=-1)

        # Compose label
        label = f"{frame}"

        # Put label text
        cv2.putText(
            image,
            label,
            (cx + 8, cy - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA
        )

    # Prepare output path
    directory = os.path.dirname(image_path)
    filename = os.path.basename(image_path)
    name, ext = os.path.splitext(filename)

    annotated_filename = f"{name}_annotated{ext}"
    annotated_path = os.path.join(directory, annotated_filename)

    # Save annotated image
    cv2.imwrite(annotated_path, image)

    return annotated_path
