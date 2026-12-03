const input = document.getElementById("movieInput");

const suggestionBox = document.getElementById("suggestions");

const form = document.querySelector("form");

if(form){

form.addEventListener("submit",()=>{

    const btn=document.getElementById("recommendBtn");

    btn.disabled=true;

    btn.innerHTML=`
    <span class="spinner-border spinner-border-sm"></span>
    Finding Recommendations...
    `;

});

}

if(input){

input.addEventListener("input", async ()=>{

    const query = input.value;

    if(query.length < 2){

        suggestionBox.innerHTML="";

        return;

    }

    const response = await fetch(

        `/autocomplete?query=${query}`

    );

    const movies = await response.json();

    suggestionBox.innerHTML="";

    movies.forEach(movie=>{

        const item=document.createElement("a");

        item.className="list-group-item list-group-item-action";

        item.innerText=movie;

        item.onclick=()=>{

            input.value=movie;

            suggestionBox.innerHTML="";

        }

        suggestionBox.appendChild(item);

    });

});

document.addEventListener("click",(e)=>{

    if(e.target!==input){

        suggestionBox.innerHTML="";

    }

});

}