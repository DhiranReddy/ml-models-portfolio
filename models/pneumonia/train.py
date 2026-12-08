from common.vision import main

if __name__ == "__main__":  # guard needed: DataLoader workers re-import this module
    main("pneumonia", "pneumoniamnist", flip=False,  # a flipped chest X-ray puts the heart on the wrong side
         notes="Chest X-rays of children aged 1-5 from one hospital in Guangzhou (Kermany et al., 2018). Will not transfer to adult or portable X-rays.")
