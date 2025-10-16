#!/usr/bin/env python
# coding: utf-8
# author: Xinlu Yu(yuxinlu698@paii-labs.com)

from PIL import Image
import numpy as np
import os, sys, cv2
from scipy import ndimage
from scipy.ndimage import binary_fill_holes
import time, csv, copy

class ImagePostprocessor:
  def __init__(self, character, bc=None):
    """
    Initialize the ImageCompositor class for ImagePostprocessor operations.
    if bc, need to config the bc image to model path
    
    """
    self.character = character
    if bc:
      self.bc = bc
    else:
      self.bc = None
    
  def load_images(self, predicted_img_path, predicted_mask_path,
                background_img_path):
    """
    Load images using OpenCV and convert to appropriate formats.
    Args:
        predicted_img_path (str): Path to the predicted image
        predicted_mask_path (str): Path to the mask image
        background_img_path (str): Path to the background image
    Returns:
        tuple: (original background image, predicted image, mask image)
    """
    # Load background with OpenCV
    original = cv2.imread(background_img_path)
    original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

    # Read the image with alpha channel
    predicted = cv2.imread(predicted_img_path, cv2.IMREAD_UNCHANGED)


    # Ensure the image has 4 channels (i.e., is in RGBA format)
    if predicted is None:
      raise FileNotFoundError(f"Image not found: {predicted_img_path}")
    # if predicted.shape[2] != 4:
    #   raise ValueError("Image does not have an alpha channel (not RGBA)")

    # Convert BGRA (OpenCV default) to RGBA
    predicted = cv2.cvtColor(predicted, cv2.COLOR_BGR2RGB)

    predict_mask_img = cv2.imread(predicted_mask_path)
    predict_mask_img = cv2.cvtColor(predict_mask_img, cv2.COLOR_BGR2RGB)
    return original, predicted, predict_mask_img
  
  def inverse_red_mask_to_alpha_stream(self, red_mask,
                                erode=True,
                                horizontal_dilate=False, kernel_size=10,
                                iterations=1,):
    """
    Extract a red mask from an image, invert it, dilate the non-transparent areas,
    and optionally invert back to get a smaller red mask

    Args:
        image_path (str): Path to the input image with red mask
        output_path (str, optional): Path to save the output image with alpha
        dilate (bool): Whether to dilate the non-transparent areas
        kernel_size (int): Size of dilation kernel if dilate=True
        iterations (int): Number of dilation iterations if dilate=True
        invert_back (bool): Whether to invert the mask back to get a smaller red mask
        output_inverted_back_path (str, optional): Path to save the inverted back image

    Returns:
        tuple: (PIL.Image with the inverse mask as alpha,
                PIL.Image with the inverted back mask as alpha or None if invert_back=False)
    """
    # Dilate the inverse mask to expand the non-transparent areas
    # print('red_mask', red_mask.shape)
    # print(red_mask)
    
    if erode:
      # dilate all the directions
      kernel = np.ones((kernel_size, kernel_size), np.uint8)
      # inverse_mask = cv2.dilate(inverse_mask, kernel, iterations=iterations)
      # dilate only custome directions
      custom_kernel = np.zeros((kernel_size, kernel_size), np.uint8)
      # set the middle horizontal line to 1 (for left and right dilation)
      mid_point = kernel_size // 2
      # quarter_point = mid_point + mid_point//2
      # double_quarter_point = quarter_point + (mid_point//2)//2
      custom_kernel[mid_point, :] = 1
      # # set the upper vertical line to 1 (for upward dilation)
      custom_kernel[mid_point:, mid_point] = 1
      # dilate using the custom kernel
      # print(red_mask)
      red_mask = cv2.erode(red_mask, kernel, iterations=iterations)
    if horizontal_dilate:
      horizontal_kernel = np.zeros((1, kernel_size), np.uint8)
      # set all elements in the single row to 1 (for left and right dilation only)
      horizontal_kernel[0, :] = 1
      red_mask = cv2.dilate(red_mask, horizontal_kernel,
                                iterations=iterations)
    else:
      red_mask = red_mask
    # Create a transparent image with the inverse mask
    # h, w = img_rgb.shape[:2]
    # rgba_image = np.zeros((h, w, 4), dtype=np.uint8)
    # rgba_image[:, :, :3] = img_rgb
    # rgba_image[:, :, 3] = red_mask
    #
    # # Convert to PIL Image
    # pil_image = Image.fromarray(rgba_image)

    # Save if output path is provided
    return red_mask

  def inverse_red_mask_to_alpha(self, predict_mask_img, output_path=None,
                                dilate=True,
                                horizontal_dilate=False, kernel_size=10,
                                iterations=1,
                                invert_back=False,
                                output_inverted_back_path=None):
    """
    Extract a red mask from an image, invert it, dilate the non-transparent areas,
    and optionally invert back to get a smaller red mask

    Args:
        image_path (str): Path to the input image with red mask
        output_path (str, optional): Path to save the output image with alpha
        dilate (bool): Whether to dilate the non-transparent areas
        kernel_size (int): Size of dilation kernel if dilate=True
        iterations (int): Number of dilation iterations if dilate=True
        invert_back (bool): Whether to invert the mask back to get a smaller red mask
        output_inverted_back_path (str, optional): Path to save the inverted back image

    Returns:
        tuple: (PIL.Image with the inverse mask as alpha,
                PIL.Image with the inverted back mask as alpha or None if invert_back=False)
    """
    # Convert from BGR to RGB (OpenCV uses BGR by default)
    # print(img)
    img_rgb = cv2.cvtColor(predict_mask_img, cv2.COLOR_BGR2RGB)

    # Create a mask for red pixels
    # Define lower and upper bounds for red color in RGB
    lower_red = np.array([150, 0, 0])
    upper_red = np.array([255, 50, 50])

    # Create binary mask where red pixels are 255, others are 0
    red_mask = cv2.inRange(img_rgb, lower_red, upper_red)

    # Invert the mask - red areas become 0, everything else becomes 255
    inverse_mask = cv2.bitwise_not(red_mask)

    # Save the original inverse mask for comparison
    original_inverse_mask = inverse_mask.copy()

    # Dilate the inverse mask to expand the non-transparent areas
    if dilate:
      # dilate all the directions
      kernel = np.ones((kernel_size, kernel_size), np.uint8)
      # inverse_mask = cv2.dilate(inverse_mask, kernel, iterations=iterations)
      # dilate only custome directions
      custom_kernel = np.zeros((kernel_size, kernel_size), np.uint8)
      # set the middle horizontal line to 1 (for left and right dilation)
      mid_point = kernel_size // 2
      # quarter_point = mid_point + mid_point//2
      # double_quarter_point = quarter_point + (mid_point//2)//2
      custom_kernel[mid_point, :] = 1
      # # set the upper vertical line to 1 (for upward dilation)
      custom_kernel[mid_point:, mid_point] = 1
      # dilate using the custom kernel
      inverse_mask = cv2.dilate(inverse_mask, kernel, iterations=iterations)
    if horizontal_dilate:
      horizontal_kernel = np.zeros((1, kernel_size), np.uint8)
      # set all elements in the single row to 1 (for left and right dilation only)
      horizontal_kernel[0, :] = 1
      inverse_mask = cv2.dilate(inverse_mask, horizontal_kernel,
                                iterations=iterations)

    # Create a transparent image with the inverse mask
    h, w = img_rgb.shape[:2]
    rgba_image = np.zeros((h, w, 4), dtype=np.uint8)
    rgba_image[:, :, :3] = img_rgb
    rgba_image[:, :, 3] = inverse_mask

    # Convert to PIL Image
    pil_image = Image.fromarray(rgba_image)

    # Save if output path is provided
    if output_path:
      pil_image.save(output_path, format="PNG")
      # print(f"Image with inverse alpha mask saved to {output_path}")

    # Optionally invert back to get a smaller red mask
    inverted_back_pil = None
    if invert_back:
      # Invert the dilated inverse mask to get the smaller red mask
      smaller_red_mask = cv2.bitwise_not(inverse_mask)

      # Create a new RGBA image with the smaller red mask
      rgba_inverted_back = np.zeros((h, w, 4), dtype=np.uint8)
      rgba_inverted_back[:, :, :3] = img_rgb
      rgba_inverted_back[:, :, 3] = smaller_red_mask

      # Convert to PIL Image
      inverted_back_pil = Image.fromarray(rgba_inverted_back)

      # Save if output path is provided
      if output_inverted_back_path:
        inverted_back_pil.save(output_inverted_back_path, format="PNG")
        # print(
        #   f"Image with smaller red mask saved to {output_inverted_back_path}")

    return pil_image, inverted_back_pil

  def poisson_blend_region(self, img1_pil, img2, bbox, output_path=None):
    """
    Use OpenCV's Poisson blending for seamless blending of regions

    Parameters:
    img1_path (str): Path to the first image (destination) original_output_path
    img2_path (str): Path to the second image (source) background_image_path
    output_path (str): Path to save the result
    bbox (tuple): Bounding box coordinates (left, top, right, bottom)
    """

    # Resize second image to match first if needed
    img1 = cv2.cvtColor(np.array(img1_pil), cv2.COLOR_RGB2BGR)
    # print(img1.shape)
    if img1.shape != img2.shape:
      img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    # print(img1.size)
    # Define the bounding box
    left, top, right, bottom = bbox
    width = right - left
    height = bottom - top

    # Extract the region from second image
    source_region = img2[top:bottom, left:right]
    # print(source_region.shape)
    # Create a mask (white rectangle on black background)
    mask = np.zeros(img1.shape, img1.dtype)
    mask[top:bottom, left:right] = 255

    # Define the center point of the region
    center = (left + width // 2, top + height // 2)

    # Use Poisson blending
    start = time.time()
    result = cv2.seamlessClone(source_region, img1,
                               mask[top:bottom, left:right], center,
                               cv2.NORMAL_CLONE)
    # print(f'seamless clone duration: {time.time() - start}')
    # Save the result
    result = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

    return result

  def   get_predicted_mask_alpha(self, img_rgb, pil=False):
    """
    Extract a red mask from an image, invert it, dilate the non-transparent areas,
    and optionally invert back to get a smaller red mask

    Args:
        image_path (str): Path to the input image with red mask
        output_path (str, optional): Path to save the output image with alpha
        dilate (bool): Whether to dilate the non-transparent areas
        kernel_size (int): Size of dilation kernel if dilate=True
        iterations (int): Number of dilation iterations if dilate=True
        invert_back (bool): Whether to invert the mask back to get a smaller red mask
        output_inverted_back_path (str, optional): Path to save the inverted back image

    Returns:
        tuple: (PIL.Image with the inverse mask as alpha,
                PIL.Image with the inverted back mask as alpha or None if invert_back=False)
    """

    # Create a mask for red pixels
    # Define lower and upper bounds for red color in RGB
    lower_red = np.array([150, 0, 0])
    upper_red = np.array([255, 50, 50])

    # Create binary mask where red pixels are 255, others are 0
    red_mask = cv2.inRange(img_rgb, lower_red, upper_red)
    if pil:

      h, w = img_rgb.shape[:2]
      # Create a new RGBA image with the smaller red mask
      rgba_inverted_back = np.zeros((h, w, 4), dtype=np.uint8)
      rgba_inverted_back[:, :, :3] = img_rgb
      rgba_inverted_back[:, :, 3] = red_mask

      # # Convert to PIL Image
      inverted_back_pil = Image.fromarray(rgba_inverted_back)
      return inverted_back_pil
    else:
      return red_mask

  def complex_composite_1(self, predicted, predict_red_mask_array,
                          original_bg, 
                          bbox=[320, 370, 400, 420], blend=False, output_path=None):
    """
    Combine two alpha layer images, apply the combined alpha to a predicted image,
    then place it on a background image using OpenCV instead of PIL.

    Args:
        predicted_img_path (str): Path to the pre dicted image without transparency
        predicted_mask_path (str): Path to mask image with alpha layer
        background_img_path (str): Path to the background image
        output_path (str): Path where the final composite will be saved
        bbox (list): Bounding box coordinates for poisson blending [x1, y1, x2, y2]
        blend (bool): Whether to use poisson blending
    """
    total_start = time.time()
    if original_bg.shape[2] == 4:
    # Convert from RGBA to RGB
        original = cv2.cvtColor(original_bg, cv2.COLOR_BGRA2BGR)
        # original = cv2.cvtColor(original_bg, cv2.COLOR_BGR2RGB)
    else:
        # If it doesn't have 4 channels, just use it as is
        original = original_bg
    # Open all images - keep PIL for initial loading since it handles RGBA well
    # original = original_bg
    # print(original.shape)
    inverse_red_start = time.time()
    # inverse_red_mask_src, inverse_red_mask_src_alpha1 = self.inverse_red_mask_to_alpha_stream(predict_mask_img)
    # print(predict_red_mask_array)
    inverse_red_mask_src_alpha1_array = self.inverse_red_mask_to_alpha_stream(predict_red_mask_array, erode=True, kernel_size=15)
    # print(inverse_red_mask_src_alpha1_array.shape)
    inverse_red_end = time.time()
    # print(
    #   f'get first inverse_red src duration: {inverse_red_end - inverse_red_start}')
    predict_mask_duration = round(time.time() - inverse_red_start, 8)
    # print(
    #   f'get final inverse red array duration: {time.time() - inverse_red_start}')
    # Convert PIL images to OpenCV format
    predicted_np = np.array(predicted).astype(np.float32)
    alpha_np = inverse_red_mask_src_alpha1_array
    # print(predicted_np.shape)

    # Resize background if needed to match predicted image size
    if original.shape[0] != predicted_np.shape[0] or original.shape[1] != \
      predicted_np.shape[1]:
      # print('yes')
      original = cv2.resize(original,
                            (predicted_np.shape[1], predicted_np.shape[0]))
      # print(predicted_np.shape)

    # Create composite using OpenCV
    # Create a 3-channel background image
    composite = original
    # print('composite', composite.shape)

    # Create normalized alpha channels for blending (float32, range 0-1)
    alpha_norm = alpha_np.astype(np.float32) 
    # print(sum(alpha_norm))
    # print(alpha_norm.shape)

    # Apply alpha blending equation for each channel
    apply_start = time.time()
    original = original.astype(np.float32)
    # print('alpha_norm', alpha_norm.shape)
    # print('original', original.shape)
    # print('predicted_np', predicted_np.shape)
    for c in range(3):
      composite[:, :, c] = (1 - alpha_norm) * original[:, :,
                                              c] + alpha_norm * predicted_np[:,
                                                                :,
                                                                c]
    apply_duration = time.time() - apply_start
    print(f'apply processing duration is: {apply_duration}')
    # Convert back to uint8
    composite = composite.astype(np.uint8)
    # cv2.imwrite('composite_test1.png', cv2.cvtColor(composite, cv2.COLOR_RGB2BGR))

    # Apply poisson blending if requested
    if blend:
      blend_start = time.time()
      result = self.poisson_blend_region(composite, original, bbox)
      # print('blend result: ', result.shape)
      blend_end = time.time()
      blend_duration = round(blend_end - blend_start, 8)
      # print(f'blending duration: {blend_end - blend_start}')
      total_end = time.time()
      total_duration = round(total_end - total_start, 8)
      if output_path:
        cv2.imwrite(output_path, result)
      return result

    else:
      total_end = time.time()
      total_duration = round(total_end - total_start, 8)
      # Save the result directly
      if composite.shape[2] == 4:
    # Convert from RGBA to RGB
          image_rgb = cv2.cvtColor(composite, cv2.COLOR_BGRA2BGR)
      else:
          # If it doesn't have 4 channels, just use it as is
          image_rgb = composite
      if output_path:
        cv2.imwrite(output_path, image_rgb)
      return image_rgb
  def complex_composite_torso(self, predicted, red_mask, original_img,
                              background, alpha_torso, output_path=None, ):
    """
    Combine two alpha layer images, apply the combined alpha to a predicted image,
    then place it on a background image.

    Args:
        predicted_img_path (str): Path to the predicted image without transparency
        alpha_img1_path (str): Path to first image with alpha layer
        alpha_img2_path (str): Path to second image with alpha layer
        background_img_path (str): Path to the background image
        output_path (str): Path where the final composite will be saved
    """
    # Convert from BGR to RGB (OpenCV uses BGR by default)

    inverse_red_start = time.time()
    # inverse_red_mask_src, red_mask = self.get_predicted_mask_alpha(pred_mask_img_rgb)
    red_mask = np.round(red_mask *255.).astype(np.uint8)
    # print('red_mask', red_mask.shape)
    # _, inverse_red_mask_src = inverse_red_mask_to_alpha(predicted_mask_path, dilate=False, invert_back=True)
    inverse_red_end = time.time()
    total_start = time.time()
    # alpha_src1 = Image.open(alpha_img1_path).convert("RGBA")
    predicted = Image.fromarray(predicted)
    # print(
    #   f'get first inverse_red src duration: {inverse_red_end - inverse_red_start}')

    # Ensure all images are the same size as the predicted image
    if background.size != predicted.size:
      background = background.resize(predicted.size)

    # Extract alpha channels from both alpha sources
    # _, _, _, inverse_red_mask_src_alpha1 = inverse_red_mask_src.split()
    # print('inverse_red_mask_src_alpha1', inverse_red_mask_src_alpha1.size)

    # Create the final composite

    # print(alpha_torso.size)
    _, _, _, alpha2_torso = alpha_torso.split()
    # alpha2_torso = np.array(alpha_torso.convert('RGB'))
    # print(alpha2_torso.size)
    torso_dilate_start = time.time()
    alpha_np = np.array(alpha2_torso)
    kernel_size = 22
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    iterations = 1  # Try 2 or 3 for more dilation
    dilated_alpha = cv2.dilate(alpha_np, kernel, iterations=iterations)
    torso_dilate_end = time.time()
    # print(
      # f'torso dilation duration: {torso_dilate_end - torso_dilate_start}')

    # combined_alpha =  dilated_alpha
    # Apply to the shoulder/torso mask to original image
    # add the extra hair region onto the original image
    combine_start = time.time()
    composite = Image.new("RGBA", predicted.size, color='white')
    composite.paste(background, (0, 0))

    # predicted_with_alpha = predicted.copy()
    # predicted_with_alpha.putalpha(Image.fromarray(red_mask))
    # original_shoulder_with_alpha = original_img.copy()
    # original_shoulder_with_alpha.putalpha(Image.fromarray(dilated_alpha))
    # composite.paste(predicted_with_alpha, (0, 0), predicted_with_alpha)
    # composite.paste(original_shoulder_with_alpha, (0, 0),
    #                 original_shoulder_with_alpha)
    predicted_with_alpha = Image.merge("RGBA", (*predicted.split()[:3], Image.fromarray(red_mask)))
    original_with_alpha = Image.merge("RGBA", (*original_img.split()[:3], Image.fromarray(dilated_alpha)))
    # Paste with alpha masks
    composite.alpha_composite(predicted_with_alpha)
    composite.alpha_composite(original_with_alpha)

    combine_end = time.time()
    # print(
    #   f'final combination duration: {combine_end - combine_start}')

    # print('*' * 80)
    # Save the result
    
    if output_path:
      if output_path.lower().endswith('.jpg') or output_path.lower().endswith(
      '.jpeg'):
        composite = composite.convert("RGB")
      composite.save(output_path)
    # print(np.array(composite))
    return np.array(composite.convert("RGB"))

# Example usage


def load_images(predicted_img_path, predicted_mask_path,
                background_img_path, ):
  """
  Load images using OpenCV and convert to RGBA format
  """
  # Load background with OpenCV
  original = cv2.imread(background_img_path)
  original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
  # predicted = Image.open(predicted_img_path).convert("RGBA")
  # Read the image with alpha channel
  predicted = cv2.imread(predicted_img_path, cv2.IMREAD_UNCHANGED)

  # Ensure the image has 4 channels (i.e., is in RGBA format)
  if predicted is None:
    raise FileNotFoundError(f"Image not found: {predicted_img_path}")
  if predicted.shape[2] != 4:
    raise ValueError("Image does not have an alpha channel (not RGBA)")

  # Convert BGRA (OpenCV default) to RGBA
  predicted = cv2.cvtColor(predicted, cv2.COLOR_BGRA2RGBA)

  predict_mask_img = cv2.imread(predicted_mask_path)
  return original, predicted, predict_mask_img

if __name__ == "__main__":
  background_image_dir = '/data/user/chenziyi253/metrical-tracker/output/xinlu010/jpegs'
  pred_image_dir_w_neck = '/data/user/chenziyi253/GaussianBlendshapes/output/face/xinlu010_comb_sam/seq_tiktok_multi_jaw_lip_unfreeze_cont_ep100_jaw1k_cont2_ep100_jaw1k/ep100/openai_answer0/openai_answer0_0_sm/split_40000'
  pred_image_dir_wo_neck = '/data/user/chenziyi253/GaussianBlendshapes/output/face/xinlu010_comb_wo_neckb/seq_tiktok_multi_jaw_lip_unfreeze_cont_ep100_jaw1k_cont2_ep100_jaw1k/ep100/openai_answer0/openai_answer0_0_sm/split_40000'
  pred_image_dir = pred_image_dir_w_neck
  seg_mask_dir = '/data/user/chenziyi253/INSTA/data/xinlu010/seg_mask/'
  alpha_image_dir = '/data/user/chenziyi253/INSTA/data/xinlu010/images/'
  output_dir = '/data/user/lulu/src/paii/smirk/tmp/xinlu010/sam1_deploy2'
  bg_file = '/data/user/lulu/src/paii/sam2/data/xinlu011/bc.jpg'
  # bg_file = '/data/user/lulu/src/paii/INSTA/gs_data/xinlu010/bc.jpg'
  torso_image_dir = '/data/user/lulu/src/paii/sam2/data/xinlu011/torso_imgs'
  os.makedirs(output_dir, exist_ok=True)
  compositor = ImagePostprocessor()
  result = []
  for i in range(0, 5):
    background_img_path = os.path.join(background_image_dir,
                                       f'{str(i + 1).zfill(5)}.jpeg')
    predicted_img_path = os.path.join(pred_image_dir,
                                      f'pred_{str(i).zfill(5)}.png')
    alpha_img1_path = os.path.join(pred_image_dir,
                                   f'pred_mask_{str(i).zfill(5)}.png')
    torso_path = os.path.join(torso_image_dir, f'{str(i).zfill(5)}.png')
    seg_mask_path = os.path.join(seg_mask_dir, f'{str(i).zfill(5)}.png')
    output_path = os.path.join(output_dir, f'{str(i).zfill(5)}.png')
    # complex_composite(predicted_img_path, alpha_img1_path, seg_mask_path, background_img_path, bg_file, output_path, blend=False, extra_hair=None )
    original, predicted, predict_mask_img = compositor.load_images(
      predicted_img_path=predicted_img_path,
      predicted_mask_path=alpha_img1_path,
      background_img_path=background_img_path)
    predict_red_mask_array = compositor.get_predicted_mask_alpha(predict_mask_img)
    _, predicted_mask_duration, apply_duration, total_duration = compositor.complex_composite_1(
      predicted, predict_red_mask_array,
      original, output_path=None,
      bbox=[320, 370, 373, 410], blend=True)

    # print(result)
    result.append([predicted_mask_duration, apply_duration, total_duration])
    # print(f'individual frame postprocessing duration: {total_duration}')
    # print('*' * 80)
  # print(
  #   f'average predicted_mask duration: {np.mean([item[0] for item in result[1:]])}')
  # print(f'apply duration: {np.mean([item[1] for item in result[1:]])}')
  # print(f'total duration: {np.mean([item[2] for item in result[1:]])}')

  # Save the result list to a CSV file
  # csv_output_path = os.path.join(output_dir, "processing_times.csv")
  # with open(csv_output_path, mode='w', newline='') as csv_file:
  #   csv_writer = csv.writer(csv_file)
  #   csv_writer.writerow(["Frame Index", "Predict Mask Duration", "Blend Duration", "Total Duration"])
  #   for idx, durations in enumerate(result):
  #     csv_writer.writerow([idx] + durations)

  # print(f"Processing times saved to {csv_output_path}")




