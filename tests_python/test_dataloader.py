import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna

class MockDataset(bdna.Dataset):
    def __init__(self, size=10):
        super().__init__()
        self.size = size
        # Precompute dummy tensors
        self.data = [
            bdna.Tensor.from_list([float(i), float(i)*2.0], shape=[2]) 
            for i in range(size)
        ]

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return self.data[idx]

def test_dataloader():
    print("==================================================")
    print(" BDNA PYTHON API: DataLoader Integration          ")
    print("==================================================")
    
    bdna.init_runtime(1)
    
    dataset = MockDataset(size=10)
    print(f"Created Python dataset of size {len(dataset)}")
    
    loader = bdna.DataLoader(dataset, batch_size=4, shuffle=True)
    print("Initialized C-Engine DataLoader with batch_size=4, shuffle=True")
    
    print("Fetching batches...")
    batches_fetched = 0
    total_elements = 0
    
    for i, batch in enumerate(loader):
        data = batch.to_list()
        print(f"  -> Batch {i}: shape={batch.shape}, data={data}")
        batches_fetched += 1
        total_elements += batch.shape[0]
        
    assert batches_fetched == 3, f"Expected 3 batches (4, 4, 2), got {batches_fetched}"
    assert total_elements == 10, f"Expected 10 total elements, got {total_elements}"
    
    print("\nSUCCESS! Python Dataset fed into C DataLoader successfully.")
    bdna.shutdown_runtime()

if __name__ == '__main__':
    test_dataloader()
