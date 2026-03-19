# El árbol conversacional debe de estar en un estado específico
# iniciar en el nivel contextual 1, e ir avanzando conforme a
# las decisiones que toma el usuario, como si fuera una máquina 
# de estados
# Declaración de librerías
import numpy
import random
import json
import pickle
from pathlib import Path
from keras_preprocessing.sequence import pad_sequences

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data'
MODELS_DIR = BASE_DIR / 'models'

with open(DATA_DIR / 'intents_level1.json', encoding='utf-8') as file:
    data_NivelI = json.load(file)
NI = dict()
for info in data_NivelI['intents']:
    NI.setdefault(info['tag'], info['patterns'])
model_NI = pickle.load(open(MODELS_DIR / 'lstm_model.pkl', 'rb'))
tokenizer_NI = pickle.load(open(MODELS_DIR / 'tokenizer.pkl', 'rb'))

def instancer(inp, model, tags):
    inp = inp.lower().replace("á", "a").replace("é", "e").replace("í", "i").replace("ó", "o")
    inp = inp.replace("ú", "u").replace("¿", "").replace("?", "")
    txt = [inp]
    seq = tokenizer_NI.texts_to_sequences(txt)
    padded = pad_sequences(seq, maxlen=6)
    results = model.predict(padded)
    results_index = numpy.argmax(results)
    tag = list(tags.keys())[results_index]
    maxscore = numpy.max(results)
    return tag, maxscore
import pandas as pd

# Supongamos que tienes un DataFrame llamado df y quieres buscar el texto "ejemplo" en la columna "texto"
# Reemplaza 'texto' con el nombre de tu columna y 'ejemplo' con el texto que estás buscando.
df = pd.read_csv(DATA_DIR / 'books_catalog.csv')
def buscar_texto(texto, df, columna):
    texto = texto.lower()  # Convierte el texto a minúsculas
    resultados = []  # Almacena las filas encontradas
    
    # Itera sobre el DataFrame y busca coincidencias parciales en la columna especificada
    for index, row in df.iterrows():
        contenido = str(row[columna]).lower()  # Convierte el contenido de la columna a minúsculas
        if contenido in texto or texto in contenido:
            resultados.append(row)  # Si hay una coincidencia, agrega toda la fila a los resultados
    
    return resultados  # Si no se encuentra, devuelve None

# Ejemplo de uso:
#oracion = "Harry Potter"

# Llama a la función y pasa la oración, el DataFrame y el nombre de la columna
#fila_encontrada = buscar_texto(oracion, df, 'Book')

# Imprime la fila encontrada
#print("Fila encontrada:")
#print(fila_encontrada)
Saludos=["hola","Hola","hola!","Hola!","mucho gusto","mucho gusto!", "buenos dias", "buenos dias!", "buenas noches","buenas noches!", "como estas"]
Despedidas = ["adios", "Adios","hasta luego","Hasta luego", "nos vemos", "hasta pronto", "hasta mañana", "hasta la vista", "que tengas un buen dia", "bye", "Bye"]

responseNI = "Booky: ¡Hola! soy Booky, el chatbot de la biblioteca ¿En qué puedo ayudarte?"
responseNIIA = "Booky: Perfecto ¿Lo quieres buscar por autor, título, ISBN, o género?"
responseNIIA1 = "Booky: Genial, dime el autor que quieres buscar"
responseNIIA2 = "Booky: Genial, dime el título que quieres buscar"
responseNIIA3 = "Booky: Genial, dime el ISBN que quieres buscar"
responseNIIA4 = "Booky: Genial, dime el género que quieres buscar"
responseNIIB = "Booky: Perfecto! ¿Quieres que te recomiende a base a un autor, género, popularidad o lenguaje?"
responseNIIB1 = "Booky: Genial, dime el autor que más te gusta"
responseNIIB2 = "Booky: Asombroso, dime el genero de libros que más te gusta"
responseNIIB3 = "Booky: Enhorabuena, quieres ver los 10 más populares o los menos populares?"
responseNIIB4 = "Booky: Okay! En que idioma te gusta leer?"
responseNIIC = "Booky: Los horarios son de Lunes a Viernes: 8AM - 10PM, Sábado a Domingo: 10AM - 8PM y días festivos: 12AM - 6PM.<br>¿Hay algo más en lo que te pueda ayudar?"
responseNIIC1 = "Booky: El lunes abrimos de: 8AM - 10PM.<br>¿Hay algo más en lo que te pueda ayudar?"
responseNIIC2 = "Booky: El martes abrimos de: 8AM - 10PM.<br>¿Hay algo más en lo que te pueda ayudar?"
responseNIIC3 = "Booky: El miércoles abrimos de: 8AM - 10PM.<br>¿Hay algo más en lo que te pueda ayudar?"
responseNIIC4 = "Booky: El jueves abrimos de: 8AM - 10PM.<br>¿Hay algo más en lo que te pueda ayudar?"
responseNIIC5 = "Booky: El viernes abrimos de: 8AM - 10PM.<br>¿Hay algo más en lo que te pueda ayudar?"
responseNIIC6 = "Booky: El sábado abrimos de: 10AM - 8PM.<br>¿Hay algo más en lo que te pueda ayudar?"
responseNIIC7 = "Booky: El domingo abrimos de: 10AM - 8PM.<br>¿Hay algo más en lo que te pueda ayudar?"
responseNIID = " Booky: Dime el título del libro quieres rentar!"
responseNIIE = "Booky: Qué necesitas? puedo ayudarte a decirte las secciones de la biblioteca o encontrar el baño"
responseNIIE1 = "Booky: El baño se encuentra en el primer piso al fondo del pasillo a la derecha.<br>¿Necesitas ayuda en algo más?"
responseNIIE2 = """Booky: Sección de Ficción (Planta Baja, Pasillo A):
Esta sección está ubicada en la planta baja, en el Pasillo A. Aquí encontrarás una amplia gama de novelas, cuentos y obras literarias de autores reconocidos y emergentes.

Sección de No Ficción (Planta Baja, Pasillo B):
Justo al lado de la sección de Ficción en la planta baja, en el Pasillo B, está la sección de No Ficción. Este espacio alberga libros informativos, educativos, historias reales y guías prácticas.

Sección de Niños y Jóvenes (Primer Piso, Área Infantil):
Para llegar a esta sección, sube al primer piso y dirígete al Área Infantil. Aquí encontrarás libros ilustrados para niños, novelas juveniles y actividades educativas para jóvenes lectores.

Sección de Referencia (Segundo Piso, Sala de Estudio):
En el segundo piso, en la Sala de Estudio, está la sección de Referencia. Esta área está equipada con enciclopedias, diccionarios, libros académicos y recursos de investigación.

Sección de Arte y Cultura (Planta Baja, Pasillo C):
De vuelta en la planta baja, en el Pasillo C, encontrarás la sección de Arte y Cultura. Aquí hay libros sobre arte, música, cine, arquitectura y cultura en general.

Sección de Café y Lectura (Planta Baja, Área de Cafetería):
Para una experiencia de lectura relajada, dirígete al Área de Cafetería en la planta baja. Puedes disfrutar de un buen libro mientras tomas un café en los cómodos sofás y mesas disponibles..<br>¿Necesitas ayuda en algo más?
"""

# Función del Nivel contextual 1:
def Activar_NI(mensaje):
    # Pregunta inicial cuando se ingresa en el nivel contextual NI    
    
    inp = mensaje.lower()
    tag, maxscore = instancer(inp, model_NI, NI)
    if maxscore > 0.5 or inp == 'salir' or inp in Saludos or inp in Despedidas                       or inp.count('buscar') >0:
        if inp in Saludos:
            response="Booky: Es un gusto verte en la biblioteca! ¿En que te puedo ayudar?"
            return 'NI', response
        if inp in Despedidas:
            response="Booky: Hasta luego! Espero verte de nuevo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
            return 'NI', response
        if inp == 'salir':
            response="Booky: Hasta luego, fue un gusto hablar contigo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
            return 'NI', response

        if tag == 'BuscarLibro' or inp.count('buscar') > 0:
            if inp.count('autor') > 0:
                return 'NIIA1', responseNIIA1
            elif inp.count('titulo') > 0:
                return 'NIIA2',responseNIIA2
            elif inp.count('isbn') > 0:
                return 'NIIA3',responseNIIA3
            elif inp.count('genero') > 0:
                return 'NIIA4',responseNIIA4
            else:
                return 'NIIA',responseNIIA

        if tag == 'RecomendarLibro':
            if inp.count('autor') > 0:
                return 'NIIB1',responseNIIB1
            elif inp.count('genero') > 0:
                return 'NIIB2',responseNIIB2
            elif inp.count('popularidad') > 0:
                return 'NIIB3',responseNIIB3
            elif inp.count('lenguaje') > 0 or inp.count('idioma') > 0:
                return 'NIIB4',responseNIIB4
            return 'NIIB',responseNIIB

        if tag == 'ConsultarHorario':
            if inp.count('lunes') > 0:
                return 'NI',responseNIIC1
            elif inp.count('martes') > 0:
                
                return 'NI',responseNIIC2
            elif inp.count('miercoles') > 0:
                
                return 'NI',responseNIIC3
            elif inp.count('jueves') > 0:
                
                return 'NI',responseNIIC4
            if inp.count('viernes') > 0:
                
                return 'NI',responseNIIC5
            elif inp.count('sabado') > 0:
                
                return 'NI',responseNIIC6
            elif inp.count('domingo') > 0:
                
                return 'NI',responseNIIC7
            
            return 'NI',responseNIIC
        if tag == 'ConsultarRentaLibros':
            
            return 'NIID',responseNIID
        if tag == 'AyudaGeneral':
            if inp.count('baño') > 0:
                
                return 'NI',responseNIIE1
            elif inp.count('secciones') > 0 or inp.count('seccion') > 0:
                
                return 'NI',responseNIIE2
            
            return 'NIIE',responseNIIE
    else:
        response="Booky: Lo siento, pero no entendí tu petición, ¿Podrías decirlo de otra forma?"
        return 'NI', response
# Función del Nivel contextual IIA:
def Activar_NIIA(mensaje):
    # Pregunta inicial cuando se ingresa en el nivel contextual NIIA
    print("Booky: Perfecto ¿Lo quieres buscar por autor, título, ISBN, o género?")    
    inp = mensaje.lower()
    
    if inp == 'volver':
        return 'NI', responseNI
    elif inp in Despedidas:
        response = "Booky: Nos vemos! Espero verte de nuevo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response

    elif inp == 'salir':
        response="Booky: Hasta luego, fue un gusto hablar contigo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', responseNI

    elif inp.count('autor') > 0:
        return 'NIIA1', responseNIIA1

    elif inp.count('titulo') > 0:
        return 'NIIA2', responseNIIA2

    elif inp.count('isbn') > 0:
        return 'NIIA3', responseNIIA3
    elif inp.count('genero') > 0:
        return 'NIIA4', responseNIIA4
    else:
        response="Booky: Lo siento, pero no entendí ¿Cómo lo quieres buscar?"
        return 'NIIA', response
# Función del Nivel contextual IIB:
def Activar_NIIB(mensaje):
    # Pregunta inicial cuando se ingresa en el nivel contextual NIIA
    print("Booky: Perfecto! ¿Quieres que te recomiende a base a un autor, genero, popularidad o lenguaje?")    
    
    inp = mensaje.lower()
    
    if inp == 'volver':
        return 'NI', responseNI
    
    elif inp in Despedidas:
        response="Booky: Bon voyage! Espero vuelvas. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response
    
    elif inp == 'salir':
        response="Booky: Hasta luego, fue un gusto hablar contigo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response

    elif inp.count('autor') > 0:
        return 'NIIB1', responseNIIB1

    elif inp.count('genero') > 0:
        return 'NIIB2', responseNIIB2

    elif inp.count('popularidad') > 0:
        return 'NIIB3', responseNIIB3
    elif inp.count('lenguaje') > 0 or inp.count('idioma') > 0:
        return 'NIIB4', responseNIIB4
    else:
        response="Booky: Lo siento, pero no entendí ¿Cómo lo quieres buscar?"
        return 'NIIB', response

def Activar_NIIE(mensaje):
    print("Booky: Que necesitas? puedo ayudarte a decirte las secciones de la biblioteca o encontrar el baño")
    inp = mensaje.lower()
    
    if inp == 'volver':
        return 'NI', responseNI
    
    elif inp in Despedidas:
        response = "Booky: Bon voyage! Espero vuelvas. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response
    
    elif inp == 'salir':
        response="Booky: Hasta luego, fue un gusto hablar contigo"
        return 'NI', response

    elif inp.count('baño') > 0:
        return 'NI', responseNIIE1

    elif inp.count('seccion') > 0:
        return 'NI', responseNIIE2

    elif inp.count('secciones') > 0:
        return 'NI', responseNIIE2
    else:
        response = "Booky: Lo siento, pero no entendí ¿Qué quieres encontrar, el baño o las secciones?"
        return 'NIIE', response
def Activar_NIID(mensaje):
    print(" Booky: Dime el titulo del libro quieres rentar!")
    inp = mensaje.lower()
    fila_encontrada = buscar_texto(inp, df, 'Book')
    if inp == 'volver':
        return 'NI', responseNI
    elif inp in Despedidas:
        response= "Booky: Arrivaderci! Espero vuelvas. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response
    elif inp == 'salir':
        response= "Booky: Hasta luego, fue un gusto hablar contigo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response
    elif not fila_encontrada:
        response = "Booky: No se encontro el libro que quieres T_T, intenta con otro! "
        return 'NIID', response
    else:
        if len(fila_encontrada) > 1:
            response="Booky: Existen varios libros con este titulo, dime cual quieres rentar:<br>"
            for fila in fila_encontrada:
                response += f"{fila['Book']}<br>"
            return 'NI', response
            
        else:
            if fila_encontrada[0]['Disponible'] == 1:
                response=f"Booky: Haz rentado el libro {fila_encontrada[0]['Book']}, asegúrate de devolverlo antes de una semana!"
                for index, row in df.iterrows():
                    contenido = str(row['Book']).lower()  # Convierte el contenido de la columna a minúsculas
                    if fila_encontrada[0]['Book'] in contenido:
                        df[index, 'Disponible'] = 0 
                return 'NI', response
            else:
                response="Booky: Lo siento, parece que te ganaron el libro! No se encuentra disponible en el momento, intenta con otro!"
                return 'NIID', response

# Función del Nivel contextual IIA1:
def Activar_NIIA1(mensaje):
    # Pregunta inicial cuando se ingresa en el nivel contextual NIIA1
    print("Booky: Genial, dime el autor que quieres buscar")    
    
    inp = mensaje.lower()
    fila_encontrada = buscar_texto(inp, df, 'Author(s)')
    if inp == 'volver':
        return 'NI', responseNI
    elif inp in Despedidas:
        response="Booky: Nos vemos! Espero verte de nuevo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response
    elif inp == 'salir':
        response="Booky: See ya! Fue un gusto hablar contigo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response
    elif not fila_encontrada:
        response="Booky: No se encontro el autor que pediste en la biblioteca, intenta con otro!"
        return 'NIIA1', response
    else:
        response="Booky: Libros que te encontramos del autor que mencionaste:<br>"
        for fila in fila_encontrada:
            if fila['Online']==1:
                response += f"Titulo: {fila['Book']}, está disponible para leer en linea!<br>"
            else:
                response += f"Titulo: {fila['Book']},<br>"
        return 'NI', response

# Función del Nivel contextual IIA2:
def Activar_NIIA2(mensaje):
    # Pregunta inicial cuando se ingresa en el nivel contextual NIIA2
    print("Booky: Genial, dime el titulo que quieres buscar")    
    
    inp = mensaje.lower()
    fila_encontrada = buscar_texto(inp, df, 'Book')
    if inp == 'volver':
        return 'NI', responseNI
    elif inp in Despedidas:
        response="Booky: Adios! Espero verte de nuevo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response
    elif inp == 'salir':
        response="Booky: Que tengas buen dia, fue un gusto hablar contigo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response
    elif not fila_encontrada:
        response="Booky: No se encontro el titulo que pediste en la biblioteca, pero intenta con otro!"
        return 'NIIA2', response
    else:
        response="Booky: Libros que te encontramos con el titulo que mencionaste:<br>"
        for fila in fila_encontrada:
            if fila['Online']==1:
                response += f"Titulo: {fila['Book']}, está disponible para leer en linea!<br>"
            else:
                response += f"Titulo: {fila['Book']},<br>"
        return 'NI', response

def Activar_NIIA3(mensaje):
    # Pregunta inicial cuando se ingresa en el nivel contextual NIIA2
    print("Booky: Genial, dime el ISBN que quieres buscar")    

    inp = mensaje.lower()
    fila_encontrada = buscar_texto(inp, df, 'ISBN')
    if inp == 'volver':
        return 'NI', responseNI
    elif inp in Despedidas:
        response="Booky: Nos vemos! Espero verte de nuevo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response
    elif inp == 'salir':
        response="Booky: Hasta luego, fue un gusto hablar contigo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response
    elif not fila_encontrada:
        response="Booky: No se encontro el ISBN que pediste en la biblioteca, pero intenta con otro!"
        return 'NIIA3', response
    else:
        response="Booky: Libros que te encontramos con el ISBN que mencionaste:<br>"
        for fila in fila_encontrada:
            if fila['Online']==1:
                response += f"Titulo: {fila['Book']} <br>Autor: {fila['Author(s)']}, está disponible para leer en linea!<br>"
            else:
                response += f"Titulo: {fila['Book']} <br>Autor: {fila['Author(s)']}<br>"
        return 'NI', response
def Activar_NIIA4(mensaje):
    # Pregunta inicial cuando se ingresa en el nivel contextual NIIA2
    print("Booky: Genial, dime el genero que quieres buscar")    
    
    inp = mensaje.lower()
    fila_encontrada = buscar_texto(inp, df, 'Genre')
    if inp == 'volver':
        return 'NI', responseNI
    elif inp in Despedidas:
        response="Booky: Nos vemos! Espero verte de nuevo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response
    elif inp == 'salir':
        response="Booky: Hasta luego, fue un gusto hablar contigo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response
    elif not fila_encontrada:
        response="Booky: No se encontro el genero que pediste en la biblioteca, pero intenta con otro!"
        return 'NIIA4', response
    else:
        response="Booky: Libros que te encontramos del genero que mencionaste:<br>"
        for fila in fila_encontrada:
            if fila['Online']==1:
                response += f"Titulo: {fila['Book']} <br>Autor: {fila['Author(s)']}, está disponible para leer en linea!<br>"
            else:
                response += f"Titulo: {fila['Book']} <br>Autor: {fila['Author(s)']}<br>"
        return 'NI', response
        
# Función del Nivel contextual IIB1:
def Activar_NIIB1(mensaje):
    # Pregunta inicial cuando se ingresa en el nivel contextual NIIA1
    print("Booky: Genial, dime el autor que más te gusta")    
    inp = mensaje.lower()
    fila_encontrada = buscar_texto(inp, df, 'Author(s)')
    if inp == 'volver':
        return 'NI', responseNI
    elif inp in Despedidas:
        response="Booky: Nos vemos! Espero verte de nuevo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response
    elif inp == 'salir':
        response="Booky: Hasta luego, fue un gusto hablar contigo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response
    elif not fila_encontrada:
        response="Booky: No se encontro el autor que pediste en la biblioteca, intenta con otro!"
        return 'NIIB1', response
    else:
        response="Booky: Libro que te recomendamos del autor que mencionaste:<br>"
        recomendacion = random.choice(fila_encontrada)
        response += recomendacion['Book']
        return 'NI', response
        
# Función del Nivel contextual IIB2:
def Activar_NIIB2(mensaje):
    # Pregunta inicial cuando se ingresa en el nivel contextual NIIA1
    print("Booky: Asombroso, dime el genero de libros que más te gusta")    
    inp = mensaje.lower()
    fila_encontrada = buscar_texto(inp, df, 'Genre')
    if inp == 'volver':
        return 'NI', responseNI
    elif inp in Despedidas:
        response="Booky: Nos vemos! Espero verte de nuevo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response
    elif inp == 'salir':
        response="Booky: Hasta luego, fue un gusto hablar contigo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response
    elif not fila_encontrada:
        response="Booky: No se encontro el genero que pediste en la biblioteca, pero intenta con otro!"
        return 'NIIB2', response
    else:
        response="Booky: Libro que te recomendamos del genero que mencionaste:<br>"
        recomendacion = random.choice(fila_encontrada)
        if recomendacion['Online']==1:
            response += f"Titulo: {recomendacion['Book']} <br>Autor: {recomendacion['Author(s)']}, está disponible para leer en linea!<br>"
        else:
            response += f"Titulo: {recomendacion['Book']} <br>Autor: {recomendacion['Author(s)']}<br>"
        return 'NI', response
def obtener_10_filas(df, columna_orden):
    # Ordena el DataFrame por la columna especificada de forma descendente
    df_ordenado = df.sort_values(by=columna_orden, ascending=False)
    
    # Obtiene las 10 primeras y las 10 últimas filas
    primeras_10 = df_ordenado.head(10).to_dict(orient='records')
    ultimas_10 = df_ordenado.tail(10).to_dict(orient='records')
    
    return primeras_10, ultimas_10
# Función del Nivel contextual IIB3:
def Activar_NIIB3(mensaje):
    # Pregunta inicial cuando se ingresa en el nivel contextual NIIA1
    print("Booky: Genial, quieres ver los 10 más populares o los menos populares?")    
    inp = mensaje.lower()
    primeras_10_filas, ultimas_10_filas = obtener_10_filas(df, 'Approximate sales in millions')
    if inp == 'volver':
        return 'NI', responseNI
    elif inp in Despedidas:
        response="Booky: Nos vemos! Espero verte de nuevo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response
    elif inp == 'salir':
        response="Booky: Hasta luego, fue un gusto hablar contigo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response
    elif inp.count('más') >0 or inp.count('mas') >0:
        response="Booky: Muy bien, parece que te gusta lo mainstream<br>"
        for fila in primeras_10_filas:
            if fila['Online']==1:
                response+=f"Titulo: {fila['Book']} <br>Autor: {fila['Author(s)']}, está disponible para leer en linea!<br>"
            else:
                response+=f"Titulo: {fila['Book']} <br>Autor: {fila['Author(s)']}<br>"
        return 'NI', response
    elif inp.count('menos') >0:
        response="Booky: Ooo tenemos un hipster eh<br>"
        for fila in ultimas_10_filas:
            if fila['Online']==1:
                response+=f"Titulo: {fila['Book']} <br>Autor: {fila['Author(s)']}, está disponible para leer en linea!<br>"
            else:
                response+=f"Titulo: {fila['Book']} <br>Autor: {fila['Author(s)']}<br>"
        return 'NI', response
    else:
        response="Booky: Esperaba una respuesta tal como 'los 10 más populares' o 'los 10 menos populares'"
        return 'NIIB3', response

def Activar_NIIB4(mensaje):
    # Pregunta inicial cuando se ingresa en el nivel contextual NIIA1
    print("Booky: Okay! En que lenguaje te gusta leer?")    
    inp = mensaje.lower()
    fila_encontrada = buscar_texto(inp, df, 'Original language')
    if inp == 'volver':
        return 'NI', responseNI
    elif inp in Despedidas:
        response="Booky: Nos vemos! Espero verte de nuevo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response
    elif inp == 'salir':
        response="Booky: Hasta luego, fue un gusto hablar contigo. (Ps. Si quieres volver a hablar conmigo, solo escribe 'Hola')"
        return 'NI', response
    elif not fila_encontrada:
        response="Booky: No se encontro el lenguaje que pediste en la biblioteca, pero intenta con otro!"
        return 'NIIB4', response
    else:
        recomendacion = random.choice(fila_encontrada)
        if recomendacion['Online']==1:
            response += f"Titulo: {recomendacion['Book']} <br>Autor: {recomendacion['Author(s)']}, está disponible para leer en linea!<br>"
        else:
            response += f"Titulo: {recomendacion['Book']} <br>Autor: {recomendacion['Author(s)']}<br>"
        return 'NI', response
# Implementación de casos correspondientes para cada nivel del Booky
# Nivel contextual inicial por defecto, el primero

maquina_estados = {'NI': Activar_NI,
                   'NIIA': Activar_NIIA,
                   'NIIA1': Activar_NIIA1,
                   'NIIA2': Activar_NIIA2,
                   'NIIA3': Activar_NIIA3,
                   'NIIA4': Activar_NIIA4,
                   'NIIB': Activar_NIIB,
                   'NIIB1': Activar_NIIB1,
                   'NIIB2': Activar_NIIB2,
                   'NIIB3': Activar_NIIB3,
                   'NIIB4': Activar_NIIB4,
                   'NIID' : Activar_NIID,
                   'NIIE': Activar_NIIE
                   }

def chat1(mensaje, Nivel='NI'):  
    Nivel, mensajeRecibido = maquina_estados[Nivel](mensaje)
    return Nivel, mensajeRecibido