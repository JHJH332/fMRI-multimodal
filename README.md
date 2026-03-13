# fMRI-multimodal

## Setup
pip install -r requirements.txt

## Run (GPU)
python main.py --data_pkl data/sample.pkl --device cuda --epochs 10 --batch_size 4

## References

The design of the multimodal attention mechanism was inspired by the following paper:

Wang, H., Ren, C., & Yu, Z. (2025).  
*Multimodal sentiment analysis based on multiple attention*.  
Engineering Applications of Artificial Intelligence, 140, 109731.
