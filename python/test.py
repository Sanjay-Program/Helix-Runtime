import bdna
import sys

def main():
    print("Testing BDNA Python Bindings...")
    
    try:
        # Initialize thread pool with 4 threads
        print("Initializing runtime...")
        bdna.init_runtime(4)
        
        # Create a 64MB allocator
        print("Creating NUMA-aware allocator...")
        allocator = bdna.BDNAAllocator(64 * 1024 * 1024, bdna.BDNAAllocator.NUMA_LOCAL)
        
        # Try to load a non-existent model (expect failure, but tests API mapping)
        print("Testing model load (expecting ValueError for dummy path)...")
        try:
            model = bdna.BDNAModel("dummy_model.gguf", allocator=allocator)
            print("ERROR: Should have failed to load dummy model")
            sys.exit(1)
        except ValueError as e:
            print(f"Correctly caught error: {e}")
            
        print("Shutting down runtime...")
        bdna.shutdown_runtime()
        
        print("\nBDNA Python Bindings Test: PASSED")
    except Exception as e:
        print(f"Failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
