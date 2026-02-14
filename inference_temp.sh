# multi_image_&_prompt

SPLIT=0
INPUT_JSON=/mnt/cache/yangquan/datasets/image_edit/local_only_diff_view_split/local_only_diff_view_part_0_${SPLIT}_filter.json
OUTPUT_JSON=/mnt/cache/yangquan/datasets/image_edit/local_only_diff_view_split/local_only_diff_view_part_0_${SPLIT}_filter_relight.json

python inference_multi_prompt_temp.py \
  --input_json "$INPUT_JSON"\
  --prompt_txt /mnt/cache/yangquan/users/bhc/different_view/Qwen-Image-Edit-2509-Relight/relight.txt \
  --prompt_txt2 /mnt/cache/yangquan/users/bhc/different_view/Qwen-Image-Edit-2509-Relight/relight2.txt \
  --steps 4 \
  --output_json "$OUTPUT_JSON"\
  --guidance-scale 1.0 