class Car:
  def __init__(self,brand,model,mileage):
    self.brand=brand
    self.model=model
    self.mileage=mileage

  
  def display_info(self):
    print(self.brand,self.model,self.mileage)



class ElectricCar(Car):
  def __init__(self,brand,model,mileage,battery_capacity):
    super().__init__(brand,model,mileage)
    
    self.battery_capacity=battery_capacity


  def display_battery(self):
    print(self.battery_capacity)


car=Car("Bmw","X7",90)
car.display_info()
ec=ElectricCar("Bmw","X7",90,100)
ec.display_battery()
