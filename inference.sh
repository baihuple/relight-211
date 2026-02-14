# 平视
# python inference.py \
#   --images /mnt/cache/yangquan/datasets/image_edit/images_part_0000_bhc/seg-image/images_1/007656_seed7698_2x3_img1_Add.png \
#   --prompt "Lower the camera below eye level while keeping the object upright." \
#   --steps 4 \
#   --guidance-scale 1.0 \
#   --out cat_below_eye_level.png

# muti_prompt
python inference_multi_prompt.py \
  --images /mnt/cache/yangquan/users/bhc/segmentation/sam3/water.jpg \
  --prompt_txt /mnt/cache/yangquan/users/bhc/different_view/Qwen-Image-Edit-2509-Relight/relight2.txt \
  --steps 4 \
  --out_dir /mnt/cache/yangquan/users/bhc/different_view/Qwen-Image-Edit-2509-Relight/result2 \
  --guidance-scale 1.0 

# multi_image_&_prompt
# python inference_batch.py \
#   --images_dir /mnt/cache/yangquan/datasets/image_edit/images_part_0000_bhc/seg-image/images_1 \
#   --prompt_txt /mnt/cache/yangquan/users/bhc/different_view/Qwen-Image-Edit-2511-LoRAs-Fast-Multi-Image-Rerun/camera_control_2.txt \
#   --steps 4 \
#   --out_dir /mnt/cache/yangquan/users/bhc/different_view/Qwen-Image-Edit-2511-LoRAs-Fast-Multi-Image-Rerun/result2 \
#   --guidance-scale 1.0 