def calcular_medias(medidas):
    soma = 0
    for i in range(len(medidas)):
        soma = soma + medidas[i]
    media = soma/len(medidas)
    return media

def calcular_dispersao(medidas, media):
    soma_quadrados = 0
    for i in range(len(medidas)):
        diferenca = medidas[i] - media
        soma_quadrados = soma_quadrados + diferenca**2
    dispersao = (soma_quadrados/len(medidas))**0.5
    return dispersao

def avaliar_sensor(medidas):
    media = calcular_medias(medidas)
    dispersao = calcular_dispersao(medidas, media)

    limite = media * 0.05
    if dispersao <= limite:
     return 1
    else:
     return 0   

def main():
   sensor1 = [100, 101, 99, 100, 100]
   sensor2 = [100, 120, 80, 110, 90]
   sensor3 = [50, 50.5, 49.5, 50.2, 49.8]
   aval1 = avaliar_sensor(sensor1)
   aval2 = avaliar_sensor(sensor2)
   aval3 = avaliar_sensor(sensor3)

   print(f"Sensor 1: {aval1}")
   print(f"Sensor 2: {aval2}")
   print(f"Sensor 3: {aval3}")

main()