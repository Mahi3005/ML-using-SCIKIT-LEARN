# def average_marks(marks):
#   average=sum(marks)/len(marks)
#   return average


# def find_max_min(numbers):
#   return max(numbers) , min(numbers)

# marks=[100,100,98]
# numbers=[100,100,98]

# max,min=find_max_min(numbers)
# print(max)
# print(min)
# print(average_marks(marks))

from functools import reduce
farenheit = lambda c : c*9/5+32

celcius = [0, 10, 20, 30]

print(list(map(farenheit,celcius)))

print(list(filter(lambda c : c>25 , celcius)))

sum = reduce(lambda a, b: a + b, celcius)
print(sum)