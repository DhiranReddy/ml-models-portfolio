from common.vision import main

if __name__ == "__main__":  # guard needed: DataLoader workers re-import this module
    main("skin_lesion", "dermamnist", ordinal=False,
         notes="HAM10000 dermatoscope images, mostly fair-skinned European patients. 7 classes; melanoma recall is the number that matters.")
