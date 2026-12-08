TABULAR = spam house_price breast_cancer heart_disease
IMAGE = pneumonia skin_lesion retinopathy
ARGS ?=

.PHONY: all tabular images app weights check $(TABULAR) $(IMAGE)
all: tabular images
tabular: $(TABULAR)
images: $(IMAGE)
$(TABULAR) $(IMAGE):
	python -m models.$@.train $(ARGS)
app:
	streamlit run app.py
weights:
	python scripts/fetch_weights.py
check:
	python -m tests.smoke
