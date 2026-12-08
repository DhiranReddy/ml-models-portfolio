from common.vision import main

if __name__ == "__main__":  # guard needed: DataLoader workers re-import this module
    main("retinopathy", "retinamnist", ordinal=True,
         notes="Only 1,600 fundus images (DeepDRiD). 5-level DR grading is hard even for large models; expect modest accuracy.")
