with open("student.txt",'w') as file:
  file.write("Name: Dhruv Branch: Computer Engineering College: GEC Rajkot")


with open("student.txt",'r') as file:
  for line in file:
    print(line.strip())