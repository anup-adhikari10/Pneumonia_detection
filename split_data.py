import splitfolders

# Input: Your current folder
input_folder = "Lung X-Ray Image"
output_folder = "Lung X-Ray Image Updated"


splitfolders.ratio(input_folder, output=output_folder, seed=42, ratio=(.7, .15, .15))

print("Dataset successfully split!")