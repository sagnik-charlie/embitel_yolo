import cv2
import os

train_image_dir = "../bdd100k_dataset/train/images"
val_image_dir = "../bdd100k_dataset/val/images"
test_image_dir = "../bdd100k_dataset/test"
split_names = ["train", "val", "test"]
missing_or_broken = []
for split,image_dir in zip(split_names,[train_image_dir, val_image_dir, test_image_dir]):
  for img_file in os.listdir(image_dir):
      path = os.path.join(image_dir, img_file)
      img = cv2.imread(path)
      if img is None:
          missing_or_broken.append(img_file)

  print(f"Total broken/missing images in {split} split:", len(missing_or_broken))
  print("Examples:", missing_or_broken[:10])

import json

train_label_path = "../bdd100k_dataset/train/annotations/bdd100k_labels_images_train.json"
val_label_path = "../bdd100k_dataset/val/annotations/bdd100k_labels_images_val.json"
split_names = ["train", "val"]
for split,label_path in zip(split_names,[train_label_path, val_label_path]):
  with open(label_path, "r") as f:
      labels = json.load(f)

  print(f"Total label entries in {split} split:", len(labels))
  # print("First entry example:\n", labels[0])
  clean_labels = []
  invalid_boxes = []

  for lbl in labels:
    img_name = lbl["name"]
    valid_objs = []

    for obj in lbl.get("labels", []):
        # Only process objects with bounding boxes
        if "box2d" in obj and obj.get("category", "") != "":
            x1, y1, x2, y2 = obj["box2d"].values()
            
            if x1 < x2 and y1 < y2:
                valid_objs.append({
                    "category": obj["category"],
                    "box2d": obj["box2d"]
                })
            else:
                invalid_boxes.append((img_name, obj))

    if len(valid_objs) > 0:
        clean_labels.append({
            "name": img_name,
            "labels": valid_objs
        })

  print(f"Original entries in {split} split:", len(labels))
  print("After cleaning:", len(clean_labels))
  print("Invalid boxes:", len(invalid_boxes))

with open(train_label_path, "r") as f:
  train_labels = json.load(f)
with open(val_label_path, "r") as f:
  val_labels = json.load(f)

vehicle_unique_categories = set()
weather_unique_categories =set()
timeofday_unique_categories = set()

for image_label_entry in train_labels:
    if 'labels' and 'attributes' in image_label_entry:
        for label_obj in image_label_entry['labels']:
            # if 'category' in label_obj and ('weather' and 'timeofday') in attribute:
                vehicle_unique_categories.add(label_obj['category'])
                weather_unique_categories.add(image_label_entry['attributes']['weather'])
                timeofday_unique_categories.add(image_label_entry['attributes']['timeofday'])

print("Vehicle Unique categories:", sorted(list(vehicle_unique_categories)))
print("Weather Unique categories:", sorted(list(weather_unique_categories)))
print("Time of day Unique categories:", sorted(list(timeofday_unique_categories)))

vehicle_class_list=['bike', 'bus', 'car','motor','train', 'truck']
import matplotlib.pyplot as plt
from collections import Counter

# Assuming 'clean_labels' is already defined from previous steps and contains the cleaned label data

category_counts = Counter()

for image_entry in train_labels:
    for label_obj in image_entry['labels']:
        if 'category' in label_obj and label_obj['category'] in vehicle_class_list:
            category_counts[label_obj['category']] += 1

# Prepare data for plotting
categories = list(category_counts.keys())
counts = list(category_counts.values())

# Create the histogram
plt.figure(figsize=(12, 6))
bars = plt.bar(categories, counts, color='skyblue')
plt.xlabel('Category')
plt.ylabel('Number of Instances')
plt.title('Histogram of Instances per Category')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()

# Add counts on top of the bars
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 1000, round(yval), ha='center', va='bottom', fontsize=9)

print("Saving histogram plot as 'Histogram of different vehicle class.png'")
plt.savefig("Histogram of different vehicle class.png")

print("Category counts:")
for category, count in category_counts.most_common():
    print(f"  {category}: {count}")

from collections import defaultdict
import pandas as pd

# Initialize a defaultdict to store counts
# Key: (weather, timeofday, vehicle_category)
vehicle_counts_by_conditions = defaultdict(int)

# Iterate through each image label entry
for image_label_entry in train_labels:
    weather = image_label_entry['attributes'].get('weather')
    timeofday = image_label_entry['attributes'].get('timeofday')

    # Iterate through the labels (objects) within each image
    if 'labels' in image_label_entry:
        for label_obj in image_label_entry['labels']:
            category = label_obj.get('category')

            # Check if the category is a vehicle and increment count
            if category in vehicle_class_list:
                vehicle_counts_by_conditions[(weather, timeofday, category)] += 1

# Prepare data for a DataFrame to display as a table
table_data = []
for (weather, timeofday, category), count in vehicle_counts_by_conditions.items():
    table_data.append({"Weather": weather, "Time of Day": timeofday, "Vehicle Category": category, "Count": count})

# Create a Pandas DataFrame
df = pd.DataFrame(table_data)

# Sort and pivot the table for better readability
# You can choose to pivot by 'Vehicle Category' or by 'Weather'/'Time of Day'
# For now, let's group by Weather and Time of Day, and show vehicle counts as columns

# If you want to see all combinations, even if count is 0, you might need to pre-fill the df
# For simplicity, this pivot will only include combinations that have counts > 0

pivot_table = df.pivot_table(
    index=['Weather', 'Time of Day'], 
    columns='Vehicle Category', 
    values='Count', 
    fill_value=0
)

print("\nVehicle Counts by Weather and Time of Day:")
print(pivot_table)
import matplotlib.pyplot as plt

# Get the data for 'clear' weather from the pivot_table
clear_weather_data = pivot_table.loc['clear']

# Sum the counts across all time of day categories for each vehicle type in clear weather
vehicle_counts_clear = clear_weather_data.sum()

# Filter out categories with zero counts if desired (optional)
vehicle_counts_clear = vehicle_counts_clear[vehicle_counts_clear > 0]

# Prepare data for plotting
categories_clear = vehicle_counts_clear.index.tolist()
counts_clear = vehicle_counts_clear.values.tolist()

# Create the bar plot
plt.figure(figsize=(14, 7)) # Increased figure size for better label visibility
bars = plt.bar(categories_clear, counts_clear, color='lightgreen')
plt.xlabel('Vehicle Category')
plt.ylabel('Number of Instances in Clear Weather')
plt.title('Number of Vehicles in Clear Weather by Category')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()

# Add counts on top of the bars
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 500, round(yval), ha='center', va='bottom', fontsize=9)

plt.savefig("Vehicle Counts in Clear Weather.png")

print("Vehicle Counts in Clear Weather:")
print(vehicle_counts_clear)

import pandas as pd

# Convert clean_labels to DataFrame
for split,labels in zip(['train','val'],[train_labels,val_labels]):
  rows = []
  for lbl in labels:
      img = lbl["name"]
      for obj in lbl["labels"]:
          if "box2d" in obj:
            x1, y1, x2, y2 = obj["box2d"].values()
            rows.append([img, obj["category"], x1, y1, x2, y2])

  df = pd.DataFrame(rows, columns=["image", "category", "x1", "y1", "x2", "y2"])

  print(f"Total annotations in {split}:", len(df))

  # check duplicate rows
  dup_annots = df.duplicated().sum()
  print("Duplicate annotations:", dup_annots)

  # check duplicate images
  dup_imgs = df["image"].duplicated().sum()
  print("Duplicate image names:", dup_imgs)

  # Drop exact duplicate annotation rows
  df_cleaned = df.drop_duplicates()

  print("After removing exact duplicates:", len(df_cleaned))

  df_cleaned["width"] = df_cleaned["x2"] - df_cleaned["x1"]
  df_cleaned["height"] = df_cleaned["y2"] - df_cleaned["y1"]

  # Filter out invalid or extreme boxes
  df_cleaned = df_cleaned[
      (df_cleaned["width"] > 1) & 
      (df_cleaned["height"] > 1) & 
      (df_cleaned["width"] < 2000) & 
      (df_cleaned["height"] < 2000)
  ]

  print("After removing outliers:", len(df_cleaned))

